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
                   learning_curve.run_worker, frozen_collection.worker):
        with pytest.raises(RuntimeError, match="execution permit"):
            worker(tmp_path / "missing", tmp_path / "out")
    assert not list(tmp_path.iterdir())


def test_arena_permit_bound_to_recorded_event(tmp_path):
    event = operator_event("ARENA_STARTED", topology="torus9", owner_type="evaluation",
                           owner_id="x", action_id="x", payload=dict(evaluation_id="x", candidate="a",
                           reference="b", root_noise=False, temperature=0))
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


@pytest.mark.parametrize("broken,mixed", [(True, False), (False, False), (False, True)])
def test_dataset_notifications_and_resume(tmp_path, monkeypatch, broken, mixed):
    import torch
    from gocube_golden import run_storage
    from gocube_golden.artifact_catalog import ArtifactCatalog
    from gocube_golden.artifact_resolver import ArtifactResolver
    from gocube_golden.run_lifecycle import archive_lineage, discard_lineage
    from gocube_golden.orchestrator_v2.workflow import embedded_arenas, _WorkflowStopped
    from test_orchestrator_v2_artifact_resolver import _make_graph

    graph = _make_graph(tmp_path)
    ref = graph.refs[4]
    resolver = ArtifactResolver(graph.runs_root)
    monkeypatch.setattr(run_storage, "RUNS_ROOT", graph.runs_root)
    root = graph.runs_root / "torus16/active/frozen"
    source = graph.roots[ref.lineage_id]
    (source / "runtime").mkdir()
    (source / "runtime/state.json").write_text('{"state":"COMPLETED"}')
    plan = dict(parent=ref.to_dict(), run_id="frozen", workflow_id="schedule", iterations=1,
                lineage_topology="torus16", execution={"device": "cpu", "workers": 4},
                self_play={"generate_only": True, "board_mix": {"16": 1}, "komi": 1.5,
                           "komi_mix": {"1.5": 1, "4.5": 2}, "master_seed": 4,
                           "games_per_iteration": 12, "mcts_simulations": 128})
    if mixed:
        plan["self_play"]["mcts_mix"] = {"32": 1, "64": 1}
    from threading import Barrier
    barrier = Barrier(2, timeout=10)
    messages, calls = [], []
    def dispatcher(root):
        return NotificationDispatcher(NotificationStore(root), background=False,
                                      transport=SimpleNamespace(send=messages.append))
    monkeypatch.setattr(frozen_collection, "create_telegram_dispatcher", dispatcher)
    monkeypatch.setattr(frozen_collection.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 2**30))
    load = torch.load
    def load_synthetic(path, **kwargs):
        if path.name == "M4.pt":
            return {"metadata": {}}
        return load(path, **kwargs)
    monkeypatch.setattr(frozen_collection.torch, "load", load_synthetic)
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
        with pytest.raises(RuntimeError, match="running"):
            archive_lineage(repo_root=tmp_path, lineage_id="frozen")
        barrier.wait()
        calls.append(len(kwargs["ids"]))
        if broken:
            raise ValueError("fake failure")
        position = SimpleNamespace(search_mode="fixed", search_simulations=kwargs["simulations"], training_eligible=True)
        return SimpleNamespace(records=[SimpleNamespace(game_id=name, positions=[position], final_action_trace=list(range(50)),
            formal_result=True, technical_termination=False, error=None) for name in kwargs["ids"]])
    monkeypatch.setattr(frozen_collection, "selfplay", play)
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="frozen", code_identity="commit"):
        if broken:
            with pytest.raises(ValueError, match="fake failure"):
                frozen_collection.collect(plan, resolver=resolver, resume=False)
            assert json.loads((root / "runtime/state.json").read_text())["state"] == "FAILED"
            assert sorted(message.split(" —")[0] for message in messages) == ["SELF-PLAY FAILED"] * 2 + ["SELF-PLAY STARTED"] * 2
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
        def pause():
            raise _WorkflowStopped()
        boundary = SimpleNamespace(check_control=pause, state={"state": "PAUSED"})
        with embedded_arenas(boundary), pytest.raises(_WorkflowStopped):
            frozen_collection.collect(plan, resolver=resolver, resume=True)
        assert json.loads((root / "runtime/state.json").read_text())["state"] == "PAUSED"
        for _ in range(2):
            assert frozen_collection.collect(plan, resolver=resolver, resume=True)["games"] == 12
        with pytest.raises(ValueError, match="fingerprint"):
            frozen_collection.collect(dict(plan, iterations=2), resolver=resolver, resume=True)
        assert not list(graph.runs_root.glob("*/datasets"))
        state = json.loads((root / "runtime/state.json").read_text())
        assert state["state"] == "COMPLETED" and state["last_committed_generation"] == 1
        archived = archive_lineage(repo_root=tmp_path, lineage_id="frozen")
        manifest = json.loads((archived / "manifest.json").read_text())
        assert manifest["status"] == "ARCHIVED" and manifest["checkpoint_hashes"] == {}
        assert manifest["parent_checkpoint"] == ref.to_dict()
        catalog = ArtifactCatalog.load(archived / "runtime/artifact-catalog.json")
        record = catalog.payload["generations"]["1"]
        assert record["transaction"]["effective_config"] == manifest["effective_config"]
        assert record["transaction"]["parent_checkpoint"] == ref.to_dict()
        count = 4 if mixed else 2
        assert len(catalog.verify(record["artifact_paths"])) == 2 * count
        shards = list((archived / "replay").glob("*.pt"))
        assert len(shards) == len(list((archived / "metrics").glob("*.json"))) == count
        if mixed:
            rows = [load(path, weights_only=True) for path in shards]
            assert sorted(row["detail"]["simulations"] for row in rows) == [32, 32, 64, 64]
            for row in rows:
                assert all(g["mcts_simulations"] == row["metadata"]["mcts_simulations"]
                           == row["detail"]["simulations"] for g in row["games"])
        with pytest.raises(ValueError, match="archived"):
            frozen_collection.collect(plan, resolver=resolver, resume=True)
        with pytest.raises(RuntimeError, match="torus16/archive/frozen/manifest.json"):
            discard_lineage(repo_root=tmp_path, lineage_id=ref.lineage_id,
                            reason="synthetic test", useful_result="none")
    assert sorted(calls) == ([2, 2, 4, 4] if mixed else [4, 8])
    assert len(messages) == 2 * count
    assert sum("SELF-PLAY COMPLETED" in m for m in messages) == count
    assert all("weights frozen" in m and "W/L/D" not in m and "ARENA" not in m
               and "Dirichlet noise: 25%" in m and "16×16" in m for m in messages)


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
    assert not plan["execution_policy"]["legacy_mcts"]
    assert plan["execution_policy"]["stages"]["example-dataset"]["self_play_backend"] == "daoqi-native-v1"
    assert plan["workflow"]["steps"][-1]["config"]["lineage_topology"] == "torus16"
    cfg["sequence"][-1]["job"]["self_play"]["board_mix"] = {"13": 1, "16": 1}
    mixed = entry.launch_operator_job(cfg, runs_root=tmp_path, check_only=True)["resolved"]
    assert mixed["workflow"]["steps"][-1]["config"]["lineage_topology"] == "torus9"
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
                lineage_topology="torus9", execution={"device": "cpu", "workers": 3},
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
    shards = [torch.load(path, weights_only=True) for path in (tmp_path / "torus9/active/frozen/replay").glob("*.pt")]
    assert {s["metadata"]["batch_komi"]: len(s["games"]) for s in shards} == {1.5: 1, 2.5: 2, 5.5: 5}
    assert all(g["komi"] == s["metadata"]["batch_komi"] for s in shards for g in s["games"])


@pytest.mark.parametrize("phase", ["STARTED", "COMPLETED", "FAILED"])
def test_notifications_require_evidence_of_game_mode(phase):
    from gocube_golden.notifications import OperatorEvent, format_event
    fields = dict(topology="torus16", owner_id="job", action_id="batch")
    noisy = dict(model="Daoqi", root_noise=True, dirichlet_epsilon=0.25)
    match = dict(evaluation_id="match", candidate="A", reference="B", root_noise=False, temperature=0)
    for invalid in (match, {**noisy, "root_noise": False}, {**noisy, "dirichlet_epsilon": 0}):
        with pytest.raises(ValueError, match="Self-play"):
            operator_event("SELF_PLAY_" + phase, owner_type="lineage", payload=invalid, **fields)
    for invalid in (noisy, {**match, "root_noise": True}, {**match, "temperature": 1},
                    {**match, "generate_only": True}, {**match, "reference": None}):
        with pytest.raises(ValueError, match="Arena"):
            operator_event("ARENA_" + phase, owner_type="evaluation", payload=invalid, **fields)
    event = operator_event("SELF_PLAY_" + phase, owner_type="lineage", payload=noisy, **fields)
    assert format_event(OperatorEvent.from_dict(event.to_dict())).startswith("SELF-PLAY " + phase)
    old = {**event.to_dict(), "event_type": "ARENA_" + phase,
           "payload": {"profile": "generate_only / frozen self-play"}}
    assert format_event(OperatorEvent.from_dict(old)).startswith("DATA COLLECTION " + phase)


@pytest.mark.parametrize("override", [{"noise": True}, {"search": {"temperature": 1}},
                                       {"root_noise": True}, {"deterministic_tie_break": False}])
def test_arena_rejects_exploration_before_start(tmp_path, override):
    from dataclasses import replace
    from test_orchestrator_v2_arena_runner import _request
    from gocube_golden.orchestrator_v2.arena_runner import ArenaRunner
    with pytest.raises(ValueError, match="exploration"):
        ArenaRunner(engine=lambda **kwargs: pytest.fail()).run(
            replace(_request(tmp_path), scientific_contract=override))


def test_generate_only_cannot_use_match_receipt():
    event = operator_event("ARENA_STARTED", topology="torus9", owner_type="evaluation",
                           owner_id="job", action_id="job", payload=dict(evaluation_id="job",
                           candidate="a", reference="b", root_noise=False, temperature=0))
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="job", code_identity="commit"):
        with pytest.raises(RuntimeError, match="correct mode"), permits.announced_arena(NullEventSink(), event):
            pytest.fail()


@pytest.mark.parametrize("settings", [{"root_noise": False}, {"dirichlet_epsilon": 0},
                                      {"external_player": {"engine": "daoqi"}}])
def test_reject_unverified_collection_before_lineage_creation(settings, tmp_path):
    with operator_entry(), permits._production_authority(
            mode="generate-only", topology="torus9", run_id="job", code_identity="commit"):
        with pytest.raises(ValueError, match="root_noise"):
            frozen_collection.collect({"run_id": "job", "self_play": settings},
                                      resolver=SimpleNamespace(runs_root=tmp_path), resume=False)
    assert not list(tmp_path.iterdir())
