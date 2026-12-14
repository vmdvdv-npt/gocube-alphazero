"""Control the real workflow/continuous state machines on temporary lineage data."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import fcntl
import json
from threading import Event
import time

import pytest

from gocube_golden.notifications import NotificationDispatcher, NotificationStore, RecordingEventSink
from gocube_golden.notifications import telegram
from gocube_golden.orchestrator_v2 import pause, operator_job, production_entrypoint as entry
from gocube_golden.orchestrator_v2.immutable_runtime import ImmutableRuntimeManager
from gocube_golden.orchestrator_v2.operator_pause import RegisteredTraining, shutdown_delivery_guard
from gocube_golden.orchestrator_v2.pause import PausePaths
from gocube_golden.process_supervision import atomic_write_json
from test_orchestrator_operator_job import parent
from test_orchestrator_v2_continuous_training import _runner


@pytest.mark.parametrize(("late", "controller_loss", "legacy"),
                         [(False, False, False), (True, False, False), (False, True, False), (False, False, True)])
def test_public_commands_pause_at_arena_boundary_and_resume_same_workflow(
        parent, tmp_path, monkeypatch, capsys, late, controller_loss, legacy):
    monkeypatch.setattr(pause, "POLL_SECONDS", .01)
    events = RecordingEventSink()
    runner, train, arena, resolver, _ = _runner(tmp_path, generations=2, cadence=1, notifier=events)
    params = {"schema": operator_job.SCHEMA, "profile": "historical-v1", "run_id": runner.config.lineage_id,
              "parent": "source/update-2400", "training": {"iterations": 2}}
    file = tmp_path / "parameters.json"
    atomic_write_json(file, params)
    paths = PausePaths(runner.lineage_root)
    workflow = resolver.runs_root / "torus9" / "orchestration" / "workflows" / runner.config.lineage_id
    entered = Event()
    synthetic_arena = arena.run

    def wait_for_pause(request):
        if not entered.is_set():
            entered.set()
            deadline = time.monotonic() + 15
            with paths.open_signal() as observed:
                while not observed[0]:
                    assert time.monotonic() < deadline
                    time.sleep(.01)
        return synthetic_arena(request)

    monkeypatch.setattr(arena, "run", wait_for_pause)
    monkeypatch.setattr(entry, "TelegramNotifier", lambda _: events)
    original_publish = events.publish
    stop_attempts = []

    def publish(event):
        if event.action_id.startswith("pause:"):
            assert not control.busy()
            assert not (workflow / "runtime" / "controller.json").exists()
            assert json.loads((workflow / "state.json").read_text())["state"] == "PAUSED"
            assert json.loads(paths.state.read_text())["pause"]["shutdown_ready_at"] == event.payload["shutdown_ready_at"]
            assert not (paths.state.parent / "active-child.json").exists()
            stop_attempts.append(event)
            if controller_loss and len(stop_attempts) == 1:
                raise SystemExit("lost controller before outbox publish")
        return original_publish(event)

    monkeypatch.setattr(events, "publish", publish)
    monkeypatch.setattr(telegram, "load_config", lambda: ("mock", "mock"))
    monkeypatch.setattr(entry, "_require_committed_job_code", lambda: None)
    monkeypatch.setattr(entry, "_entrypoint_code_identity", lambda: "test")
    monkeypatch.setattr(ImmutableRuntimeManager, "ensure", lambda _, commit: commit)
    launched = []
    monkeypatch.setattr(entry, "_launch_durable_workflow_controller",
                        lambda path, **kw: launched.append(path) or {"state": "STARTED"})
    args = [str(file), "--runs-root", str(resolver.runs_root)]
    if legacy:
        from gocube_golden.provenance import canonical_json
        registration = workflow.parent.parent / "jobs" / runner.config.lineage_id
        registration.mkdir(parents=True)
        for name, value in (
            ("parameters.json", operator_job.parse_job(params)),
            ("resolved.json", {"workflow": {}, "referee_default": "daoqi"}),
            ("execution-commit.json", {"commit": "test"}),
        ):
            (registration / name).write_text(canonical_json(value) + "\n")
        with pytest.raises(ValueError, match="LEGACY REFEREE BLOCKED"):
            entry.main(["job", *args, "--check"])
        assert not launched
        return
    assert entry.main(["job", *args, "--check"]) == 0
    checked = json.loads(capsys.readouterr().out)
    referee = checked["resolved"]["workflow"]["steps"][0]["config"]["effective_config"]["self_play"].get("referee")
    assert referee["id"] == "golden-2"
    assert entry.main(["job", *args]) == 0
    assert len(launched) == 1

    def run_workflow():
        def continuous(**kwargs):
            out = runner.run()
            return {"lineage_root": str(out.lineage_root), "state": out.state}
        from conftest import operator_entry
        from gocube_golden.orchestrator_v2.execution_permit import _test_authority
        with operator_entry(), _test_authority():
            return entry.run_workflow_from_config(
                entry.load_v2_config(launched[-1]), runs_root=resolver.runs_root,
                workflow_handlers={"continuous_training": continuous})

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_workflow)
        assert entered.wait(10)
        control = RegisteredTraining(params, resolver.runs_root)
        assert control.status()["stage"] == "arena"
        assert entry.main(["job", "--resume", *args]) == 0  # Already running.
        assert len(launched) == 1
        if late or controller_loss:
            age = pause.MAX_PAUSE_SECONDS + 1 if late else 0
            atomic_write_json(paths.request, {"id": "operator", "requested_at": time.time() - age})
            if late:
                assert entry.main(["job", "--pause", *args]) == 0
        else:
            start = time.monotonic()
            assert entry.main(["job", "--pause", *args]) == 0
            measured = time.monotonic() - start
        if controller_loss:
            with pytest.raises(SystemExit, match="lost controller"):
                future.result(timeout=10)
            assert not any(e.action_id.startswith("pause:") for e in events.events)
        else:
            assert future.result(timeout=10)["state"] == "PAUSED"
    state = control.status()
    assert state["state"] == "PAUSED" and not state["controller_active"]
    assert state["stage"] == "arena completed" and state["generation"] == 21
    assert len(arena.requests) == 1
    assert state["deadline_exceeded"] == late
    assert "error" not in state
    assert entry.main(["job", "--pause", *args]) == 0
    assert entry.main(["job", "--status", *args]) == 0
    notices = [e for e in events.events if e.action_id.startswith("pause:")]
    assert len(notices) == 1 and "Safe to shut down" in notices[0].payload["reason"]
    assert ("30-minute pause window" in notices[0].payload["reason"]) == late
    assert len({event.event_id for event in stop_attempts}) == 1
    assert len({event.payload["shutdown_ready_at"] for event in stop_attempts}) == 1
    if not late and not controller_loss:
        capsys.readouterr()
        print("CPU pause CLI seconds", measured)
    monkeypatch.setattr(telegram, "load_config", lambda: None)
    assert entry.main(["job", "--resume", *args]) == 0
    assert len(launched) == 2
    assert control.status()["state"] == "RESUMING"
    assert run_workflow()["state"] == "COMPLETED"
    assert train.calls == [21, 22] and len(arena.requests) == 2
    assert json.loads((paths.lineage / "manifest.json").read_text())["status"] == "ACTIVE"


@pytest.mark.parametrize("resumed", [False, True])
def test_saved_confirmation_retries_only_for_the_current_pause(tmp_path, monkeypatch, resumed):
    from types import SimpleNamespace

    topology = tmp_path / "torus9"
    paths = PausePaths(topology / "active" / "test")
    workflow = topology / "orchestration" / "workflows" / "test"
    plan = topology / "orchestration" / "jobs" / "test"
    plan.mkdir(parents=True)
    workflow.mkdir(parents=True)
    (plan / ".registration.lock").touch()
    (workflow / "workflow.lock").touch()
    request = {"id": "pause1", "requested_at": time.time()}
    atomic_write_json(paths.request, request)
    atomic_write_json(paths.state, {"state": "PAUSED", "pause": {
        **request, "generation": 199, "stage": "training", "completed_games": 128, "saved_games": 0}})
    atomic_write_json(workflow / "state.json", {"state": "PAUSED"})

    store = NotificationStore(paths.lineage)
    offline = NotificationDispatcher(store, transport=None, enabled=False, background=False)
    monkeypatch.setattr(entry, "TelegramNotifier", lambda _: offline)
    with (workflow / "workflow.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entry._publish_pause_confirmation(paths, workflow, plan)
        assert list(store.iter_events()) == []
    active_child = paths.state.parent / "active-child.json"
    atomic_write_json(active_child, {"pid": 123})
    with pytest.raises(RuntimeError, match="supervised generation child"):
        entry._publish_pause_confirmation(paths, workflow, plan)
    assert list(store.iter_events()) == []
    active_child.unlink()
    entry._publish_pause_confirmation(paths, workflow, plan)
    event, = store.iter_events()
    assert store.read_delivery(event.event_id).status == "BLOCKED_CONFIGURATION"

    if resumed:
        atomic_write_json(paths.resume, {"id": request["id"]})
    messages = []
    dispatcher = NotificationDispatcher(
        store, transport=SimpleNamespace(send=lambda text: messages.append(text)), background=False,
        delivery_guard=partial(shutdown_delivery_guard, paths.lineage),
    )
    assert dispatcher.requeue_blocked() == 1
    dispatcher.flush()
    dispatcher.flush()
    assert store.read_delivery(event.event_id).status == ("SUPERSEDED" if resumed else "DELIVERED")
    assert len(messages) == (0 if resumed else 1)


def test_pause_reconciles_inflight_child_after_controller_loss(tmp_path):
    from gocube_golden.orchestrator_v2.pause import GenerationPaused
    runner, _, _, _, _ = _runner(tmp_path, generations=1)
    paths = PausePaths(runner.lineage_root)
    attempts = []

    def supervised_generation(*, parent, config, output_lineage):
        attempts.append(parent.ref)
        if len(attempts) == 1:
            atomic_write_json(paths.request, {"id": "recover-me", "requested_at": time.time()})
            raise SystemExit("controller loss while child is still running")
        raise GenerationPaused({"stage": "selfplay", "completed_games": 17, "saved_games": 2})

    runner.train_one = supervised_generation
    with pytest.raises(SystemExit):
        runner.run()
    assert json.loads(paths.state.read_text())["state"] == "RUNNING"
    assert runner.run().state == "PAUSED"
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    progress = json.loads(paths.state.read_text())["pause"]
    assert progress["completed_games"] == 17 and progress["saved_games"] == 2


def test_one_poll_schedule_across_generations_and_reattachment(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from pathlib import Path

    assert pause.POLL_SECONDS == 60
    paths = PausePaths(tmp_path)
    paths.signal_path.parent.mkdir()
    polls = []
    original = Path.read_bytes

    def read_bytes(path):
        if path == paths.request:
            polls.append(time.monotonic())
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    with ExitStack() as stack:
        with pause.watch_pause(paths) as observed:
            child = stack.enter_context(paths.open_signal())
            atomic_write_json(paths.request, {"id": "new", "requested_at": time.time()})
            for _ in range(4):
                with paths.open_signal() as generation:
                    for _ in range(1000):
                        assert generation[0] == pause.RUNNING and observed() is None
            assert len(polls) == 1
        # The recovered controller must update the surviving child's original inode.
        with pause.watch_pause(paths) as recovered:
            assert recovered()["id"] == "new" and child[0] == pause.DRAIN
    assert len(polls) == 2
