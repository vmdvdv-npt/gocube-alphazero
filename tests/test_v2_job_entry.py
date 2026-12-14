import json
from types import SimpleNamespace

import pytest

from conftest import operator_entry
from gocube_golden.notifications import NotificationDispatcher, NotificationStore, NullEventSink, operator_event
from gocube_golden.orchestrator_v2 import frozen_collection, execution_permit as permits
from gocube_golden.orchestrator_v2 import operator_job as job, production_entrypoint as entry
from gocube_golden.orchestrator_v2.workflow import WorkflowSpec
from test_orchestrator_operator_arena_series import params, node


def test_python_launch_and_direct_capabilities_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="production_entrypoint job"):
        entry.launch_operator_job(params(), runs_root=tmp_path)
    with pytest.raises(RuntimeError, match="production_entrypoint job"):
        with permits._test_authority():
            pytest.fail("test authority escaped")
    assert not list(tmp_path.iterdir())


def test_workers_reject_before_reading(tmp_path):
    from gocube_golden.orchestrator_v2 import arena_child, production_generation, learning_curve
    for worker in (arena_child.run_arena_worker, production_generation.run_generation_worker,
                   learning_curve.run_worker):
        with pytest.raises(RuntimeError, match="execution permit"):
            worker(tmp_path / "missing", tmp_path / "out")
    assert not list(tmp_path.iterdir())


def test_arena_permit_bound_to_recorded_event(tmp_path):
    event = operator_event("ARENA_STARTED", topology="torus9", owner_type="evaluation",
                           owner_id="x", action_id="x")
    def permit(name):
        return permits._child_execution_permit(action_type="arena", topology="torus9",
                                               run_id=name, code_identity="commit")
    with operator_entry(), permits._production_authority(
            mode="continuous", topology="torus9", run_id="job", code_identity="commit"):
        with pytest.raises(RuntimeError, match="Telegram"), permit("x"):
            pytest.fail()
        with pytest.raises(RuntimeError, match="Telegram"), permits.announced_arena(NullEventSink(), event):
            pytest.fail()
        store = NotificationStore(tmp_path)
        sink = NotificationDispatcher(store, transport=SimpleNamespace(send=lambda text: {}), background=False)
        with permits.announced_arena(sink, event):
            assert store.read_event(event.event_id)
            with permit("x"):
                pass
            with pytest.raises(RuntimeError, match="Telegram"), permit("other"):
                pytest.fail()
        with pytest.raises(RuntimeError, match="Telegram"), permit("x"):
            pytest.fail()
        sink.close()
        with pytest.raises(RuntimeError, match="closed"), permits.announced_arena(sink, event):
            pytest.fail()


@pytest.mark.parametrize("broken", [True, False])
def test_dataset_notifications_and_resume(tmp_path, monkeypatch, broken):
    import torch
    ref = node("S1", 1).ref
    parent = SimpleNamespace(path=tmp_path / "fake.pt", ref=ref)
    resolver = SimpleNamespace(checkpoint=lambda value: parent, runs_root=tmp_path)
    plan = dict(parent=ref.to_dict(), run_id="frozen", workflow_id="schedule", iterations=1,
                execution={"device": "cpu", "workers": 4},
                self_play={"generate_only": True, "board_mix": {"16": 1}, "komi": 1.5,
                           "komi_mix": {"1.5": 1, "4.5": 2}, "master_seed": 4,
                           "games_per_iteration": 12, "mcts_simulations": 128})
    from threading import Barrier
    barrier = Barrier(2, timeout=10)
    messages, calls = [], []
    def dispatcher(root):
        return NotificationDispatcher(NotificationStore(root), background=False,
                                      transport=SimpleNamespace(send=messages.append))
    monkeypatch.setattr(frozen_collection, "create_telegram_dispatcher", dispatcher)
    monkeypatch.setattr(frozen_collection.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 2**30))
    torch.save({"metadata": {}}, parent.path)
    model = SimpleNamespace(architecture_id=job.MLV_ARCHITECTURE_ID, eval=lambda: model,
                            requires_grad_=lambda value: model)
    monkeypatch.setattr(frozen_collection, "load_model", lambda *a, **kw: model)
    def view(model, board):
        actor = SimpleNamespace(board=board, parameters=lambda: (), eval=lambda: actor,
                                requires_grad_=lambda _: actor)
        return actor
    monkeypatch.setattr(frozen_collection, "shared_board_model", view)
    monkeypatch.setattr(frozen_collection, "validate_game", lambda *a, **kw: None)
    monkeypatch.setattr(frozen_collection, "game_targets",
                        lambda *a, **kw: {"observation": torch.zeros(1, 5, 256), "z": [0]})
    def play(actor, **kwargs):
        permits.require_engine_execution("test", action="selfplay", topology="torus9")
        with pytest.raises(RuntimeError):
            permits.require_engine_execution("test", action="training", topology="torus9")
        permits.require_engine_execution("selfplay_engine.py:run", action="selfplay")
        assert kwargs["referee"]["komi"] == kwargs["board_model"].board.komi
        assert kwargs["workers"] == 2
        barrier.wait()
        calls.append(len(kwargs["ids"]))
        if broken:
            raise ValueError("fake failure")
        return SimpleNamespace(records=[SimpleNamespace(game_id=name, final_action_trace=list(range(50)),
            formal_result=True, technical_termination=False, error=None) for name in kwargs["ids"]])
    monkeypatch.setattr(frozen_collection, "selfplay", play)
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity="commit"):
        if broken:
            with pytest.raises(ValueError, match="fake failure"):
                frozen_collection.collect(plan, resolver=resolver, resume=False)
            assert sorted(message.split(" —")[0] for message in messages) == ["ARENA FAILED"] * 2 + ["ARENA STARTED"] * 2
            return
        write = frozen_collection.atomic_write_json
        def interrupt(path, *args, **kwargs):
            if path.name.startswith("shard-"):
                raise SystemExit("simulated process loss")
            write(path, *args, **kwargs)
        monkeypatch.setattr(frozen_collection, "atomic_write_json", interrupt)
        with pytest.raises(SystemExit, match="process loss"):
            frozen_collection.collect(plan, resolver=resolver, resume=False)
        monkeypatch.setattr(frozen_collection, "atomic_write_json", write)
        for _ in range(2):
            assert frozen_collection.collect(plan, resolver=resolver, resume=True)["games"] == 12
    assert sorted(calls) == [4, 8]
    assert len(messages) == 4
    assert sum("ARENA COMPLETED" in m for m in messages) == 2
    assert all("generate_only" in m and "W/L/D" not in m for m in messages)


def test_sequence_waits_then_selects_winners(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(job, "resolve_checkpoint", lambda key, **kw: node(key.split("/")[1], int(key[-1])))
    payload = {"schema": job.SCHEMA, "run_id": "schedule", "sequence": [
        {"job": params(), "not_before": "2020-01-01T12:00:00+04:00"},
        {"job": dict(params(), run_id="second")}]}
    config = tmp_path / "plan.json"
    config.write_text(json.dumps(payload))
    root = tmp_path / "runs"
    assert entry.main(["job", str(config), "--check", "--runs-root", str(root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert not root.exists()
    spec = WorkflowSpec.from_dict(result["resolved"]["workflow"])
    seen = []
    def arena(config, **kwargs):
        seen.append(config["reference_label"])
        return {"candidate_checkpoint": config["candidate_checkpoint"],
                "reference_checkpoint": config["reference_checkpoint"], "validity": "VALID",
                "metrics": {"candidate_wins": 400, "reference_wins": 368, "draws": 0, "valid_games": 768},
                "summary": {"technical_games": 0}}
    assert spec.steps[0].config["not_before"] == "2020-01-01T08:00:00+00:00"
    with operator_entry(), permits._test_authority():
        for _ in range(2):
            state = entry.run_workflow_from_config(result["resolved"], runs_root=root,
                                                   workflow_handlers={"arena": arena})
            assert state["state"] == "COMPLETED"
    assert seen == ["S4", "S3", "S2"] * 2


@pytest.mark.parametrize("stage", [{"command": "run"}, {"job": {"sequence": []}},
                                   {"job": params(), "not_before": "2026-01-01"},
                                   {"job": {**params(), "telegram": False}}])
def test_reject_unreviewed_stage(stage):
    with pytest.raises(ValueError):
        job.parse_job({"schema": job.SCHEMA, "run_id": "schedule", "sequence": [stage]})


def test_direct_workflow_cannot_execute_injected_handlers(tmp_path):
    from gocube_golden.orchestrator_v2.workflow import WorkflowRunner

    spec = WorkflowSpec.from_dict({"workflow_id": "manual", "topology": "torus9",
                                  "steps": [{"step_id": "a", "action": "arena"}]})
    with pytest.raises(RuntimeError, match="production_entrypoint job"):
        WorkflowRunner(spec, root=tmp_path, handlers={"arena": lambda **kw: pytest.fail()}).run()
    assert not list(tmp_path.iterdir())


def test_production_arena_records_start_before_engine(tmp_path, monkeypatch):
    from dataclasses import replace
    from test_orchestrator_v2_arena_runner import _request, _fake_engine
    from gocube_golden.orchestrator_v2.arena_runner import ArenaRunner

    request = replace(_request(tmp_path), profile="torus9|5ch|referee=golden-2",
                      execution_code_commit="commit")
    store = NotificationStore(tmp_path / "owner")
    sink = NotificationDispatcher(store, transport=SimpleNamespace(send=lambda text: {}), background=False)
    runner = ArenaRunner(runs_root=tmp_path, event_sink=sink)
    def fake_summary(*, engine_kwargs, **kwargs):
        assert [event.event_type for event in store.iter_events()] == ["ARENA_STARTED"]
        with permits._child_execution_permit(action_type="arena", topology="torus9",
                                              run_id=engine_kwargs["run_id"], code_identity="commit"):
            return _fake_engine(**engine_kwargs), SimpleNamespace(commit="commit")
    monkeypatch.setattr(runner, "_production_summary", fake_summary)
    with operator_entry(), permits._production_authority(
            mode="continuous", topology="torus9", run_id="job", code_identity="commit"):
        runner.run(request)
    sink.close()
    assert sorted(event.event_type for event in store.iter_events()) == ["ARENA_COMPLETED", "ARENA_STARTED"]


def test_documented_sequence_validates_both_modes(monkeypatch, tmp_path):
    from pathlib import Path
    from gocube_golden import gns_build

    def resolve(selector, *, resolver):
        value = node(selector.split("/")[1], int(selector[-4]))
        value.effective_config.config = SimpleNamespace(compatibility={
            "architecture_id": job.MLV_ARCHITECTURE_ID, "input_channels": 5}, topology="torus9",
            extensions={}, execution={}, self_play={"komi": 1.5})
        return value
    monkeypatch.setattr(job, "resolve_checkpoint", resolve)
    monkeypatch.setattr(gns_build, "load", lambda: None)
    path = Path(__file__).resolve().parents[1] / "configs/operator/sequence-example.json"
    cfg = json.loads(path.read_text())
    plan = entry.launch_operator_job(cfg, runs_root=tmp_path, check_only=True)["resolved"]
    assert [item["action"] for item in plan["workflow"]["steps"]] == [
        "wait_until", "arena", "select", "arena", "select", "frozen_collection"]
    assert plan["execution_policy"]["experimental_gns"]
    assert sum(plan["games_per_iteration_by_condition"]["s2-collection"].values()) == 200
    assert not list(tmp_path.iterdir())


def test_frozen_v5_selfplay(tmp_path, monkeypatch):
    import torch
    from test_five_channel_boards import scratch_parent
    torch.set_num_threads(1)
    ref = node("S1", 1).ref
    parent = SimpleNamespace(path=tmp_path / "S1.pt", ref=ref)
    with operator_entry():
        scratch_parent(parent.path, job.MLV_ARCHITECTURE_ID)
    resolver = SimpleNamespace(checkpoint=lambda value: parent, runs_root=tmp_path)
    plan = dict(parent=ref.to_dict(), run_id="frozen", workflow_id="schedule", iterations=1,
                execution={"device": "cpu", "workers": 3},
                self_play={"generate_only": True, "board_mix": {"9": 1}, "komi": 1.5,
                           "komi_mix": {"1.5": 1, "2.5": 2, "5.5": 5}, "master_seed": 4,
                           "games_per_iteration": 8, "mcts_simulations": 1})
    monkeypatch.setattr(frozen_collection, "create_telegram_dispatcher", lambda root:
                        NotificationDispatcher(NotificationStore(root), background=False,
                                               transport=SimpleNamespace(send=lambda msg: {})))
    monkeypatch.setattr(frozen_collection.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 2**30))
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity="commit"):
        result = frozen_collection.collect(plan, resolver=resolver, resume=False)
    assert result["training_updates"] == 0 and result["games"] == 8
    shards = [torch.load(path, weights_only=True) for path in (tmp_path / "torus9/datasets/frozen").glob("*.pt")]
    assert {s["metadata"]["batch_komi"]: len(s["games"]) for s in shards} == {1.5: 1, 2.5: 2, 5.5: 5}
    assert all(g["komi"] == s["metadata"]["batch_komi"] for s in shards for g in s["games"])
