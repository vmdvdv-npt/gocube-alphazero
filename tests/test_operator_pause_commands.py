"""Control the real workflow/continuous state machines on temporary lineage data."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
import time

import pytest

from gocube_golden.notifications import RecordingEventSink
from gocube_golden.notifications import telegram
from gocube_golden.orchestrator_v2 import operator_job, production_entrypoint as entry
from gocube_golden.orchestrator_v2.immutable_runtime import ImmutableRuntimeManager
from gocube_golden.orchestrator_v2.operator_pause import RegisteredTraining
from gocube_golden.orchestrator_v2.pause import PausePaths
from gocube_golden.process_supervision import atomic_write_json
from test_orchestrator_operator_job import parent
from test_orchestrator_v2_continuous_training import _runner


@pytest.mark.parametrize("late", [False, True])
def test_public_commands_pause_at_arena_boundary_and_resume_same_workflow(
        parent, tmp_path, monkeypatch, capsys, late):
    events = RecordingEventSink()
    runner, train, arena, resolver, _ = _runner(tmp_path, generations=2, cadence=1, notifier=events)
    params = {"schema": operator_job.SCHEMA, "run_id": runner.config.lineage_id,
              "parent": "source/update-2400", "training": {"iterations": 2}}
    file = tmp_path / "parameters.json"
    atomic_write_json(file, params)
    paths = PausePaths(runner.lineage_root)
    entered = Event()
    synthetic_arena = arena.run

    def wait_for_pause(request):
        if not entered.is_set():
            entered.set()
            deadline = time.monotonic() + 15
            while not paths.request.exists():
                assert time.monotonic() < deadline
                time.sleep(.01)
        return synthetic_arena(request)

    monkeypatch.setattr(arena, "run", wait_for_pause)
    monkeypatch.setattr(entry, "TelegramNotifier", lambda _: events)
    monkeypatch.setattr(telegram, "load_config", lambda: ("mock", "mock"))
    monkeypatch.setattr(entry, "_require_committed_job_code", lambda: None)
    monkeypatch.setattr(entry, "_entrypoint_code_identity", lambda: "test")
    monkeypatch.setattr(ImmutableRuntimeManager, "ensure", lambda _, commit: commit)
    launched = []
    monkeypatch.setattr(entry, "_launch_durable_workflow_controller",
                        lambda path, **kw: launched.append(path) or {"state": "STARTED"})
    args = [str(file), "--runs-root", str(resolver.runs_root)]
    assert entry.main(["job", *args, "--check"]) == 0
    assert entry.main(["job", *args]) == 0
    assert len(launched) == 1

    def run_workflow():
        def continuous(**kwargs):
            out = runner.run()
            return {"lineage_root": str(out.lineage_root), "state": out.state}
        return entry.run_workflow_from_config(entry.load_v2_config(launched[-1]), runs_root=resolver.runs_root,
                                              workflow_handlers={"continuous_training": continuous})

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_workflow)
        assert entered.wait(10)
        control = RegisteredTraining(params, resolver.runs_root)
        assert control.status()["stage"] == "arena"
        assert entry.main(["resume", *args]) == 0  # Already running.
        assert len(launched) == 1
        if late:
            atomic_write_json(paths.request, {"id": "late", "requested_at": time.time() - 901})
            with pytest.raises(RuntimeError, match="deadline exceeded"):
                entry.main(["pause", *args])
        else:
            start = time.monotonic()
            assert entry.main(["pause", *args]) == 0
            measured = time.monotonic() - start
        assert future.result(timeout=10)["state"] == "PAUSED"
    state = control.status()
    assert state["state"] == "PAUSED" and not state["controller_active"]
    assert state["stage"] == "arena completed" and state["generation"] == 21
    assert len(arena.requests) == 1
    if late:
        assert "error" in state
        assert not any("Safe to shut down" in str(e.payload) for e in events.events)
    else:
        assert entry.main(["pause", *args]) == 0
        assert entry.main(["status", *args]) == 0
        assert sum("Safe to shut down" in str(e.payload) for e in events.events) == 1
        capsys.readouterr()
        print("CPU pause CLI seconds", measured)
    assert entry.main(["resume", *args]) == 0
    assert len(launched) == 2
    assert control.status()["state"] == "RESUMING"
    assert run_workflow()["state"] == "COMPLETED"
    assert train.calls == [21, 22] and len(arena.requests) == 2
    assert json.loads((paths.lineage / "manifest.json").read_text())["status"] == "ACTIVE"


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
