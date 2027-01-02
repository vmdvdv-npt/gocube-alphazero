"""No production runs, self-play driver, external transport or GPU required."""
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import pytest
import torch

from gocube_golden.artifact_graph import CheckpointNode, CheckpointRef, EffectiveConfig, EffectiveConfigRef
from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.neural import model_hash
from gocube_golden.notifications import RecordingEventSink, format_event
from gocube_golden.orchestrator_v2 import operator_job, production_entrypoint, scratch_run
from gocube_golden.orchestrator_v2.execution_permit import _test_authority
from gocube_golden.orchestrator_v2.scratch_job import schedule
from gocube_golden.orchestrator_v2.scratch_training import advance, artifact, train
from gocube_golden.process_supervision import atomic_write_json, read_json
from gocube_golden.provenance import file_sha256
from gocube_golden.torus9_adaptation import AdaptationModel, FINGERPRINT, save_torch
from gocube_golden.torus9_five_channel_training import SCHEMA
from gocube_golden.torus9_m137_5ch import KOMI_ARCHITECTURE_ID, MLV_ARCHITECTURE_ID, SIZE_ARCHITECTURE_ID
from tools.arena_profiles import get_profile


def register(root, name="historical", generation=250, komi=1.5, corrupt=False):
    owner = root / "torus9/active" / name
    model = AdaptationModel()
    with torch.no_grad():
        model.pass_policy.bias.fill_(50.)
    actor = model_hash(model)
    parent = CheckpointRef("torus9", name, "M249", 249, "parent.pt", "sha256:" + "b" * 64)
    checkpoint = owner / f"checkpoints/M{generation}.pt"
    meta = {"architecture_id": model.architecture_id, "architecture_config": model.architecture_config,
            "model_hash": actor, "observation_shape": [5, 81], "komi": komi, "target_fingerprint": FINGERPRINT}
    save_torch(checkpoint, {"model_state_dict": model.state_dict(), "metadata": meta})
    atomic_write_json(checkpoint.with_suffix(".metadata.json"), meta)
    ref = CheckpointRef("torus9", name, checkpoint.stem, generation, "checkpoints/" + checkpoint.name,
                        file_sha256(checkpoint))
    atomic_write_json(owner / "manifest.json", {
        "status": "ACTIVE", "topology": "torus9", "lineage_id": name, "git_commit": "fixture",
        "parent_checkpoint": parent.to_dict(), "created_at": "fixture", "config_fingerprint": "fixture",
        "checkpoint_hashes": {ref.path: ref.sha256}})
    config = EffectiveConfig(topology="torus9", self_play={"komi": komi}, extensions={"training_driver": SCHEMA},
                             compatibility={"input_channels": 5, "observation_shape": [5, 81],
                                            "target_fingerprint": FINGERPRINT})
    atomic_write_json(owner / "config.json", config.to_dict())
    games = []
    for index in range(20):
        n = 1 + index % 3
        games.append({"game_id": f"game-{index}", "actor_hash": actor, "actor_artifact": parent.sha256,
                      "contract": FINGERPRINT, "observation": torch.ones(n, 5, 81),
                      "pi": torch.full((n, 82), 1/82), "z": torch.tensor([[1., 0., 0.]] * n),
                      "ownership": torch.zeros(n, 81, dtype=torch.long), "score": torch.full((n,), 79.5 / 81.5),
                      "legal": torch.ones(n, 82, dtype=torch.bool), "visits": torch.ones(n, 82, dtype=torch.long)})
        games[-1]["observation"][:, :2] = 0
    if corrupt:
        games[4]["score"][0] = float("nan")
    shard = owner / "replay/games.pt"
    save_torch(shard, {"generation": generation, "contract": FINGERPRINT, "actor_hash": actor,
                       "games": [*games, games[0], {"technical_termination": True}]})
    sha = file_sha256(shard)
    fresh = owner / "fresh.json"
    atomic_write_json(fresh, {"generation": generation, "shards": [{"path": str(shard), "sha": sha, "games": 23}]})
    prov = owner / "provenance.json"
    atomic_write_json(prov, {"checkpoint": ref.to_dict(), "immediate_parent": parent.to_dict(),
                             "artifact_identities": {"checkpoint": dict(artifact(owner, checkpoint).to_dict(),
                                                                        size_bytes=checkpoint.stat().st_size),
                                "fresh_replay": artifact(owner, fresh).to_dict(),
                                "replay_shard_0": dict(artifact(owner, shard).to_dict(), size_bytes=shard.stat().st_size)}})
    node = CheckpointNode(ref, False, parent, artifact(owner, fresh),
                          EffectiveConfigRef(artifact(owner, owner / "config.json"), config.fingerprint),
                          artifact(owner, prov))
    atomic_write_json(owner / f"metadata/checkpoints/{ref.checkpoint_id}.json", node.to_dict())
    return checkpoint


@pytest.fixture
def fixture(tmp_path):
    torch.set_num_threads(1)
    original = register(tmp_path)
    raw = read_json(Path("configs/operator/torus9-offline-scratch-8x128.json"))
    source = {"first": 250, "last": 250, "lineage": "historical"}
    raw["run_id"] = "scratch"
    cfg = raw["offline_scratch"]
    cfg.update(dataset={"first": 250, "last": 251, "sources": [source, source]}, batch_size=2,
               max_steps=4, validate_every=2, save_every=3,
               schedule={"warmup": 1, "rates": [.001, .0003], "stage_steps": [1]})
    cfg["arena"]["reference"] = "historical/M250"
    return raw, ArtifactResolver(tmp_path), original


def compiled(raw, resolver):
    result = production_entrypoint.launch_operator_job(raw, runs_root=resolver.runs_root, check_only=True)
    assert result["state"] == "VALIDATED"
    return result["resolved"]["workflow"]["steps"][0]["config"]


def cpu(plan, resolver, sink, control=lambda: None):
    root = scratch_run.lineage(plan, resolver, "fixture")
    with _test_authority():
        outcome = train(plan, resolver, root, device="cpu", mark=lambda *args: None, control=control, sink=sink)
    return root, outcome


def deterministic_history(rows):
    return [{k: v for k, v in row.items() if k != "positions_per_second"} for row in rows]


@pytest.mark.parametrize("mlv", [False, True])
def test_training_resume_reuse_and_mixed_arena(fixture, mlv):
    raw, resolver, original = fixture
    if mlv:
        raw["offline_scratch"]["architecture_id"] = MLV_ARCHITECTURE_ID
    plan = compiled(raw, resolver)
    assert plan["missing_generations"] == [251] and len(plan["sources"]) == 1
    sink = RecordingEventSink()
    decisions = iter([None, "PAUSED"])
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["state"] == "PAUSED" and paused["step"] == 1 and "test" not in paused
    assert root == resolver.runs_root / "torus9/active/scratch"
    assert read_json(root / "manifest.json")["parent_checkpoint"] is None
    split = read_json(root / "split.json")["membership"]
    assert [len(split[k]) for k in ("train", "validation", "test")] == [18, 1, 1]
    assert len(set(sum(split.values(), []))) == 20
    _, result = cpu(plan, resolver, sink)
    assert result["dataset"]["duplicates"] == result["dataset"]["technical_excluded"] == 1
    assert result["step"] == 4 and [r["lr"] for r in result["validation"]] == [.001, .0003]
    heads = {"policy", "wdl", "score", "ownership"}
    if mlv:
        heads.update({"area_nll", "mlv_nll"})
    assert set(result["test"]) == heads | {"total", "policy_kl", "brier", "score_mae_points",
                                           "ownership_accuracy", "policy_entropy"}
    assert json.loads((root / "metrics/validation.json").read_text()) == result["validation"]
    svg = ElementTree.parse(root / "metrics/heads.svg")
    assert len(svg.findall(".//{*}polyline")) == 2 * len(heads)
    for row in result["validation"]:
        assert row["interval_steps"] == 2
        assert row["positions_per_second"] > 0 and row["gpu_memory_peak_bytes"] is None
        assert row["grad_norm_before_clip"] >= 0 and 0 <= row["gradient_clipping_rate"] <= 1
        for values in (row, row["training"]):
            assert values["total"] == pytest.approx(sum(values[k] for k in heads))
    assert result["best"]["loss"] == min(r["total"] for r in result["validation"])
    assert result["checkpoint"]["checkpoint_id"] == f"S{result['best']['step']}"
    text = format_event(sink.events[0])
    for token in ("Offline training from scratch", "8 × 128", "M250", "OFF", "768", "golden", "0.001", "20"):
        assert token in text
    raw["run_id"] = "repeat"
    repeat, full = cpu(compiled(raw, resolver), resolver, sink)
    assert deterministic_history(result["validation"]) == deterministic_history(full["validation"])
    assert result["dataset"] == full["dataset"]
    for label in ("S0", "S4"):
        a, b = [torch.load(r / f"checkpoints/{label}.pt", weights_only=True) for r in (root, repeat)]
        assert a["metadata"]["model_hash"] == b["metadata"]["model_hash"]
        for checkpoint in (a, b):
            progress = checkpoint["progress"]
            progress["validation"] = deterministic_history(progress["validation"])
        assert a["progress"] == b["progress"]
        for key, state in a["optimizer_state_dict"]["state"].items():
            assert all(torch.equal(v, b["optimizer_state_dict"]["state"][key][k]) for k, v in state.items())
    raw["run_id"] = "reuse"
    raw["offline_scratch"]["initial_checkpoint"] = "scratch/S0"
    reused, third = cpu(compiled(raw, resolver), resolver, sink)
    assert not (reused / "checkpoints/S0.pt").exists()
    if mlv:
        parent = read_json(reused / "manifest.json")["parent_checkpoint"]
        assert parent["sha256"] == file_sha256(root / "checkpoints/S0.pt")
    assert deterministic_history(third["validation"]) == deterministic_history(result["validation"])
    profile = get_profile("torus9|komi=1.5|simulations=64|cpuct=1.25|fpu=0|watchdog=1000|5ch")
    candidate = resolver.checkpoint(result["checkpoint"])
    ids = [profile.load_identity(path) for path in (candidate.path, original)]
    models = [profile.load_parent_model(i, torch.device("cpu")) for i in ids]
    assert [m.hidden for m in models] == [128, 80]
    for model in models:
        assert [t.shape[1:] for t in model.forward_auxiliary(torch.ones(1, 5, 81))] == [(82,), (3,), (81, 3), ()]
    tasks, pairs = profile.build_tasks(run_id="paired", comparison="scratch", candidate=ids[0],
                                        reference=ids[1], master_seed=22, games=2, workers=1, workload={})
    assert len(tasks) == 2 and pairs == 1 and tasks[0]["pair_id"] == tasks[1]["pair_id"]


def test_v5_offline_arena_selects_match_komi_only(fixture):
    raw, resolver, _ = fixture
    cfg = raw["offline_scratch"]
    cfg["architecture_id"] = MLV_ARCHITECTURE_ID
    cfg["arena"].update(referee="golden-2", komi=6.5, board_size=19)
    plan = compiled(raw, resolver)
    assert plan["offline_scratch"]["arena"]["komi"] == 6.5
    assert not (resolver.runs_root / "torus9/active/scratch").exists()
    cfg["arena"]["board_size"] = 16
    assert compiled(raw, resolver)["offline_scratch"]["arena"]["board_size"] == 16
    for size, komi in [(19, 0.5), (9, 3)]:
        cfg["arena"].update(board_size=size, komi=komi)
        with pytest.raises(ValueError, match="V5"):
            operator_job.parse_job(raw)


def test_strict_preflight_and_corruption(fixture):
    raw, resolver, _ = fixture
    with pytest.raises(ValueError):
        operator_job.parse_job(dict(raw, parent="historical/M250"))
    register(resolver.runs_root, name="wrong", komi=.5)
    register(resolver.runs_root, name="nan", corrupt=True)
    raw["offline_scratch"]["dataset"]["sources"][0]["lineage"] = "wrong"
    with pytest.raises(ValueError, match="incompatible"):
        compiled(raw, resolver)
    raw["offline_scratch"]["dataset"]["sources"][0]["lineage"] = "nan"
    plan = compiled(raw, resolver)
    with pytest.raises(ValueError, match="nonfinite"):
        cpu(plan, resolver, RecordingEventSink())


def test_scheduler_plateau_minimum_and_stop():
    cfg = schedule({"rates": [.001, .0005], "min_steps": 3, "patience": 2,
                    "min_delta": .1, "stop_on_plateau": True})
    state = {"stage": 0, "start": 0, "baseline": None, "stale": 0}
    assert not any(advance(cfg, state, i, loss) for i, loss in enumerate([1., .99, 1.1], 1))
    assert state["stage"] == 1
    assert [advance(cfg, state, i, 1.) for i in range(4, 7)] == [False, False, True]


def test_continuous_action_report_pass_budget_and_final_arena(fixture):
    raw, resolver, _ = fixture
    cfg = raw["offline_scratch"]
    cfg.update(blocks=1, hidden=12, schedule={"rates": [.001]}, max_passes=.09)
    plan = compiled(raw, resolver)
    sink = RecordingEventSink()
    calls = []

    def worker(plan, root, index, adapter, commit):
        return train(plan, adapter.resolver, root, device="cpu", mark=lambda *x: None,
                     control=lambda: None, sink=sink)

    def evaluate(config):
        request = production_entrypoint._standalone_arena_request(config, resolver)
        calls.append(request)
        return {"metrics": {"valid_games": 766, "technical_games": 2}}

    with _test_authority():
        output = scratch_run.run(plan, resolver, sink_factory=lambda root: sink, worker=worker, arena_action=evaluate)
    report = read_json(Path(output["lineage_root"]) / "report.json")
    assert report["finished"] == "max_passes"
    assert report["validation"][-1]["interval_steps"] == 1
    assert report["processed_positions"] == 2 * report["optimizer_steps"]
    assert len(calls) == 1 and calls[0].candidate.ref.to_dict() == report["best_checkpoint"]
    assert calls[0].config.games == 768 and "simulations=64" in calls[0].profile
    assert calls[0].workload["color_swap"] and calls[0].workload["paired_starts"]


def test_workflow_safe_pause_resume_and_stop(fixture, monkeypatch):
    from gocube_golden.orchestrator_v2.operator_pause import RegisteredTraining, persist_shutdown_ready
    from gocube_golden.orchestrator_v2.pause import PausePaths
    from gocube_golden.orchestrator_v2.workflow import WorkflowRunner, WorkflowSpec
    import time

    raw, resolver, _ = fixture
    cfg = raw["offline_scratch"]
    cfg.update(blocks=1, hidden=10)
    del cfg["arena"]
    spec = operator_job.compile_job(raw, resolver=resolver)
    base = resolver.runs_root / "torus9"
    job = base / "orchestration/jobs/scratch"
    flow = base / "orchestration/workflows/scratch"
    atomic_write_json(job / "parameters.json", operator_job.parse_job(raw))
    atomic_write_json(job / "resolved.json", spec)
    atomic_write_json(job / "execution-commit.json", {"commit": production_entrypoint._entrypoint_code_identity()})
    (job / ".registration.lock").touch()
    paths = PausePaths(base / "active/scratch")
    request = {"id": "test", "requested_at": time.time()}
    plan = compiled(raw, resolver)
    scratch_run.lineage(plan, resolver, production_entrypoint._entrypoint_code_identity())
    atomic_write_json(paths.request, request)
    sink = RecordingEventSink()

    def worker(plan, root, index, adapter, commit):
        with paths.open_signal() as signal:
            if index == 0:
                assert signal[0]
                decisions = iter([None, "PAUSED"])
            elif index == 2:
                return train(plan, resolver, root, device="cpu", mark=lambda *x: None,
                             control=lambda: None, sink=sink)
            else:
                assert not signal[0] and index == 1
                control = RegisteredTraining(raw, resolver.runs_root)
                pending = control.stop()
                assert pending["state"] == "STOP_REQUESTED"
                assert pending["request_id"] == control.stop()["request_id"]
                with pytest.raises(ValueError, match="stop is already pending"):
                    control.pause(None)
                decisions = iter([None, "STOPPED"])
            return train(plan, resolver, root, device="cpu", mark=lambda *x: None,
                         control=lambda: next(decisions), sink=sink)

    def action(config, **kwargs):
        return scratch_run.run(config, resolver, sink_factory=lambda _: sink, arena_action=None, worker=worker)

    runner = WorkflowRunner(WorkflowSpec.from_dict(spec["workflow"]), root=flow,
                            handlers={"continuous_training": action})
    with _test_authority():
        assert runner.run()["state"] == "PAUSED"
        assert persist_shutdown_ready(paths, flow)["id"] == request["id"]
        control = RegisteredTraining(raw, resolver.runs_root)
        assert control.status()["state"] == "PAUSED"
        assert control.authorize_resume() is None
        persist = runner._persist

        def interrupted(state, **kwargs):
            if state["state"] == "SOFT_STOPPED":
                raise SystemExit("controller lost after lineage commit")
            persist(state, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(runner, "_persist", interrupted)
            with pytest.raises(SystemExit, match="controller lost"):
                runner.run()
        assert read_json(flow / "state.json")["state"] == "RUNNING"
        stopped = runner.run()
        assert stopped["state"] == "SOFT_STOPPED"
        assert stopped["acknowledged_request"]["id"] == read_json(paths.request.with_name("soft-stop.json"))["id"]
        assert control.status()["state"] == "SOFT_STOPPED"
        assert read_json(paths.state)["active_generation"] == 2
        assert runner.run()["state"] == "COMPLETED"
        assert read_json(paths.state)["active_generation"] == 4


def test_supervised_pair_mixed_architecture_cpu(fixture, tmp_path, monkeypatch):
    from gocube_golden.orchestrator_v2 import ArenaRunner
    from gocube_golden.orchestrator_v2.scratch_training import Checkpoints, ScratchTrainer
    from gocube_golden.orchestrator_v2.operator_job import _arena_step
    from gocube_golden.torus9_m137_5ch import ScratchGraphNet

    # Use the actual immutable checkout and signed Arena child with two
    # synthetic pass-biased players. Never open a production checkpoint.
    monkeypatch.setenv("AZ_ORCHESTRATOR_RUNTIME_ROOT", str(tmp_path / "execution"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    raw, resolver, _ = fixture
    plan = compiled(raw, resolver)
    commit = production_entrypoint._entrypoint_code_identity()
    root = scratch_run.lineage(plan, resolver, commit)
    for name in ("split.json", "dataset.json"):
        atomic_write_json(root / name, {})
    trainer = ScratchTrainer(plan["offline_scratch"], "cpu")
    assert isinstance(trainer.model, ScratchGraphNet)
    with torch.no_grad():
        trainer.model.pass_policy.bias.fill_(50.)
    store = Checkpoints(root, plan["offline_scratch"], {"fixture": True})
    store.save(trainer, {})
    candidate = resolver.checkpoint(store.last)
    reference = resolver.checkpoint(plan["reference"])
    item = dict(plan["offline_scratch"]["arena"], games=2, mcts_simulations=1, id="pair")
    config = _arena_step(raw, item, candidate, reference, None, execution_commit=None)["config"]
    config["arena_config"].update(workers=1, games_per_worker=1, device="cpu",
                                  inference_batch_rows=1, strict_production=False)
    request = production_entrypoint._standalone_arena_request(config, resolver)
    with _test_authority(code_identity=commit):
        result = ArenaRunner(runs_root=tmp_path, event_sink=RecordingEventSink()).run(request)
    assert result.output_dir.parent == tmp_path / "torus9/evaluations"
    assert not list(result.output_dir.rglob("*.pt"))
    assert result.validity == "VALID" and sum(result.wld) == 2


def test_intermediate_arena_recovery_and_checkpoint_integrity(fixture):
    raw, resolver, _ = fixture
    raw["offline_scratch"].update(blocks=1, hidden=10)
    raw["offline_scratch"]["arena"]["every_steps"] = 2
    plan = compiled(raw, resolver)
    sink = RecordingEventSink()
    root, boundary = cpu(plan, resolver, sink)
    assert boundary["state"] == "ARENA" and boundary["step"] == 2
    assert cpu(plan, resolver, sink)[1] == boundary
    with _test_authority():
        outcome = train(plan, resolver, root, device="cpu", mark=lambda *args: None,
                        control=lambda: None, sink=sink, completed_arena=2)
    assert outcome["state"] == "COMPLETED" and outcome["step"] == 4
    # Only the temporary synthetic fixture is damaged.
    (root / "checkpoints/S4.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA|sha256"):
        cpu(plan, resolver, sink)


def test_scratch_to_ordinary_operator_and_named_adam(fixture, tmp_path):
    from gocube_golden.torus9_five_channel_training import OrdinaryTrainer
    from gocube_golden.torus9_adaptation import AdaptationSelfPlayAdapter

    raw, resolver, _ = fixture
    raw["offline_scratch"].update(blocks=12, hidden=128)
    plan = compiled(raw, resolver)
    root, result = cpu(plan, resolver, RecordingEventSink())
    job = {"schema": operator_job.SCHEMA, "profile": "historical-v1", "run_id": "online", "parent": "scratch/S0",
           "training": {"iterations": 1, "learning_rate": .00002}}
    with pytest.raises(ValueError, match="trained scratch"):
        compiled(job, resolver)
    with pytest.raises(ValueError, match="trained scratch"):
        compiled(dict(job, self_play={"board_mix": {"9": 1, "19": 1}}), resolver)
    label = result["checkpoint"]["checkpoint_id"]
    job["parent"] = "scratch/" + label
    cfg = compiled(job, resolver)["effective_config"]
    assert cfg["extensions"]["training_driver"] == SCHEMA
    assert "initial_replay_buckets" not in cfg["extensions"]
    assert "referee" in cfg["self_play"]
    seed = cfg["execution"]["training_master_seed"]
    path = root / f"checkpoints/{label}.pt"
    parent = torch.load(path, weights_only=True)
    step = parent["metadata"]["optimizer_step"]
    online = OrdinaryTrainer(path, learning_rate=.00002, seed=seed, batch_size=2)
    assert (online.model.blocks_count, online.model.hidden) == (12, 128)
    assert online.update == 0 and set(online.clock_origin.values()) == {step}
    actor = AdaptationSelfPlayAdapter(online.model, run_id="test", checkpoint=path, seed=seed, device="cpu")
    assert actor.worker_context.expected_model_hash == parent["metadata"]["model_hash"]
    for group, saved in zip(online.optimizer.param_groups, parent["optimizer_state_dict"]["param_groups"]):
        assert group["lr"] == .00002 and saved["name"] == group["name"]
        state = online.optimizer.state[group["params"][0]]
        for key, tensor in parent["optimizer_state_dict"]["state"][saved["params"][0]].items():
            assert torch.equal(state[key], tensor)
    game = torch.load(resolver.runs_root / "torus9/active/historical/replay/games.pt",
                      weights_only=True)["games"][0]
    with _test_authority():
        online.step([game])
    child = tmp_path / "online.pt"
    online.save(child, config_hash="test", parent=result["checkpoint"], replay_buckets=[],
                referee=cfg["self_play"]["referee"], validation_buckets=[])
    resumed = OrdinaryTrainer(child, learning_rate=.00002, seed=seed)
    assert resumed.update == 1 and set(resumed.clock_origin.values()) == {step}
    assert model_hash(online.model) == model_hash(resumed.model)
    profile = get_profile("torus9|komi=1.5|simulations=64|cpuct=1.25|fpu=0|watchdog=1000|5ch")
    model = profile.load_parent_model(profile.load_identity(child), torch.device("cpu"))
    assert model_hash(model) == model_hash(online.model)
    assert file_sha256(path) == result["checkpoint"]["sha256"]


@pytest.mark.parametrize("version,architecture", [("v3", SIZE_ARCHITECTURE_ID), ("v4", KOMI_ARCHITECTURE_ID)])
def test_validation_winner_to_three_boards(fixture, version, architecture):
    from gocube_golden.torus9_five_channel_training import board_mix

    original, resolver, _ = fixture
    offline = read_json(Path(f"configs/operator/torus9-{version}-16x128-m250-m313-v1.json"))
    online = read_json(Path(f"configs/operator/torus9-{version}-16x128-board-mix-v1.json"))
    assert online["parent"] == offline["run_id"] + "/best-validation"
    assert operator_job.parse_job(online) == operator_job.parse_job(operator_job.parse_job(online))
    cfg = offline["offline_scratch"]
    assert (cfg["architecture_id"], cfg["blocks"], cfg["hidden"]) == (architecture, 16, 128)
    assert "initial_checkpoint" not in cfg
    with pytest.raises(ValueError, match="completed offline_scratch"):
        compiled(online, resolver)
    # Keep the actual architecture and mix. Use only the isolated fixture for learning.
    cfg.update(dataset=original["offline_scratch"]["dataset"], batch_size=2,
               max_steps=4, validate_every=2, save_every=3)
    plan = compiled(offline, resolver)
    sink = RecordingEventSink()

    def worker(plan, root, index, adapter, commit):
        return train(plan, adapter.resolver, root, device="cpu", mark=lambda *args: None,
                     control=lambda: None, sink=sink)

    with _test_authority():
        output = scratch_run.run(plan, resolver, sink_factory=lambda root: sink,
                                 worker=worker, arena_action=None)
    root = Path(output["lineage_root"])
    report = read_json(root / "report.json")
    config = compiled(online, resolver)
    assert config["parent_checkpoint"] == report["best_checkpoint"] == output["checkpoint"]
    assert config["parent_checkpoint"]["checkpoint_id"] == f"S{report['best']['step']}"
    assert config["arena_reference_parent"] and config["arena_profile"].startswith("torus19|")
    effective = EffectiveConfig.from_dict(config["effective_config"])
    assert effective.compatibility["architecture_id"] == architecture
    assert effective.extensions["scratch_parent"] == output["checkpoint"]
    assert "validation_buckets" not in effective.extensions
    mix = board_mix(effective)
    assert mix.games == mix.updates == {"9": 32, "13": 48, "19": 80}
    assert not (root.parent / online["run_id"]).exists()
    final = {"reference": online["parent"], "board_size": 13}
    result = operator_job.compile_job(dict(online, final_arena=final), resolver=resolver)
    arena = result["workflow"]["steps"][-1]["config"]
    assert arena["reference_checkpoint"] == config["parent_checkpoint"]
    assert arena["profile"].startswith("torus13|")
    if version == "v4":
        assert effective.self_play["komi"] == effective.arena["komi"] == 3.5
        for profile in (arena["profile"], config["arena_profile"]):
            assert "|komi=3.5|" in profile and "|referee=golden-2" in profile
    state = read_json(root / "runtime/state.json")
    atomic_write_json(root / "runtime/state.json", dict(state, state="RUNNING"))
    with pytest.raises(ValueError, match="completed offline_scratch"):
        compiled(online, resolver)
    atomic_write_json(root / "runtime/state.json", state)
    changed = dict(report["best_checkpoint"], sha256="sha256:" + "a" * 64)
    atomic_write_json(root / "report.json", dict(report, best_checkpoint=changed))
    with pytest.raises(ValueError, match="completed offline_scratch"):
        compiled(online, resolver)
    other = next(row for row in report["validation"] if row["step"] != report["best"]["step"])
    wrong = dict(report, best={"step": other["step"], "loss": other["total"]})
    atomic_write_json(root / "report.json", wrong)
    with pytest.raises(ValueError, match="completed offline_scratch"):
        compiled(online, resolver)
    atomic_write_json(root / "report.json", report)


def test_size_conditioning_from_registered_random_initialization(fixture):
    from gocube_golden.orchestrator_v2.board_mix import BOARDS
    from gocube_golden.torus9_five_channel_training import OrdinaryTrainer

    raw, resolver, _ = fixture
    cfg = raw["offline_scratch"]
    cfg.update(blocks=2, hidden=16, architecture_id="unknown")
    with pytest.raises(ValueError, match="architecture_id"):
        operator_job.parse_job(raw)
    cfg["architecture_id"] = SIZE_ARCHITECTURE_ID
    plan = compiled(raw, resolver)
    assert plan["offline_scratch"]["architecture_id"] == SIZE_ARCHITECTURE_ID
    root, result = cpu(plan, resolver, RecordingEventSink())
    job = {"schema": operator_job.SCHEMA, "profile": "historical-v1", "run_id": "mix", "parent": "scratch/S0"}
    with pytest.raises(ValueError, match="trained scratch"):
        compiled(job, resolver)
    job["self_play"] = {"board_mix": {"9": 1, "13": 1, "16": 1, "19": 1}}
    for label in ("S0", result["checkpoint"]["checkpoint_id"]):
        effective = compiled(dict(job, parent="scratch/" + label), resolver)["effective_config"]
        assert effective["compatibility"]["architecture_id"] == SIZE_ARCHITECTURE_ID
        assert "validation_buckets" not in effective["extensions"]
        assert set(effective["replay"]["board_targets"]) == set(BOARDS)
    source = root / "checkpoints/S0.pt"
    args = dict(seed=cfg["training_seed"], learning_rate=.001, batch_size=2, allow_size_s0=True)
    learner = OrdinaryTrainer(source, **args)
    assert set(learner.clock_origin.values()) == {0}
    weights = learner.model.size_input.weight.detach().clone()
    board = BOARDS["13"]
    game = {"observation": torch.ones(1, *board.observation_shape),
            "pi": torch.full((1, board.action_count), 1 / board.action_count),
            "z": torch.tensor([[1., 0., 0.]]), "score": torch.zeros(1),
            "ownership": torch.zeros(1, board.point_count, dtype=torch.long)}
    with _test_authority():
        learner.step([game], board=board)
    assert not torch.equal(weights, learner.model.size_input.weight)
    assert all(s["step"] == 1 for s in learner.optimizer.state.values())
    invalid = torch.load(source, weights_only=True)
    invalid["optimizer_state_dict"]["state"][0]["exp_avg"].fill_(.01)
    path = resolver.runs_root / "invalid.pt"
    save_torch(path, invalid)
    with pytest.raises(ValueError, match="zero Adam moments"):
        OrdinaryTrainer(path, **args)
    raw["run_id"] = "reuse"
    cfg["initial_checkpoint"] = "scratch/S0"
    assert compiled(raw, resolver)["initial"]["checkpoint_id"] == "S0"
    del cfg["architecture_id"]
    with pytest.raises(ValueError, match="initialization metadata"):
        compiled(raw, resolver)


def test_read_only_dataset_audit(fixture):
    from gocube_golden.orchestrator_v2.scratch_audit import audit_dataset
    from gocube_golden.orchestrator_v2.scratch_benchmark import synthetic_window

    raw, resolver, _ = fixture
    assert synthetic_window().positions == 1024
    report = audit_dataset(raw, resolver)
    assert report["generations"] == {"250": {"games": 20, "positions": 39}}
    assert report["duplicates"] == report["technical_excluded"] == 1
    assert report["excluded_total"] == 3 and report["excluded_before_replay"] == 1
    assert report["unique_observations"] == 1 and report["repeat_observations"] == 38
    assert report["invalid_games"] == 0
    assert report["visits_per_position"] == {82: 39}
    assert report["winners"] == {"black": 20}
    assert report["score_points_to_move"] == {"79.5": 39}
    assert report["entropy_nats_tenths"] == {44: 39}
    assert not (resolver.runs_root / "torus9/active/scratch").exists()


def test_dataset_audit_cli_reports_corruption(fixture, tmp_path, capsys):

    raw, resolver, _ = fixture
    register(resolver.runs_root, name="nan", corrupt=True)
    raw["offline_scratch"]["dataset"]["sources"][0]["lineage"] = "nan"
    config = tmp_path / "audit.json"
    config.write_text(json.dumps(raw))
    status = production_entrypoint.main(["job", "--dataset-audit", str(config), "--runs-root", str(resolver.runs_root)])
    report = json.loads(capsys.readouterr().out)
    assert status == 1 and report["invalid_games"] == 1
    assert report["errors"][0]["index"] == 4
    assert report["games"] == 19 and report["positions"] == 37


def test_validation_metrics_weight_short_last_batch(fixture):
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    from gocube_golden.torus9_five_channel_training import OrdinaryReplayWindow

    raw, resolver, _ = fixture
    cfg = compiled(raw, resolver)["offline_scratch"]
    trainer = ScratchTrainer(cfg, "cpu")
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.zero_()
    # Uniform predictions. Only the final position has a one-hot MCTS target.
    pi = torch.full((3, 82), 1 / 82)
    pi[2] = 0
    pi[2, 0] = 1
    game = {"observation": torch.zeros(3, 5, 81), "pi": pi,
            "z": torch.tensor([[1., 0., 0.]] * 3),
            "ownership": torch.tensor([[0] * 81, [0] * 81, [1] * 81]),
            "score": torch.tensor([0., 0., 1.])}
    window = OrdinaryReplayWindow.from_games([game])
    row = trainer.score_split(window, "validation", lambda *args: None)
    assert row["policy"] == pytest.approx(math.log(82))
    assert row["policy_kl"] == pytest.approx(math.log(82) / 3)
    assert row["ownership_accuracy"] == pytest.approx(2 / 3)
    assert row["brier"] == pytest.approx(2 / 3)
    assert row["score_mae_points"] == pytest.approx(81.5 / 3)


def test_interval_telemetry():
    from gocube_golden.orchestrator_v2.scratch_metrics import HEADS, record_step, validation_row

    progress = {}
    for norm, peak in [(8., 1024), (12., 512)]:
        record_step(progress, {"grad_norm_before_clip": norm, "gradient_clip": 8.,
                               "losses": dict.fromkeys(HEADS, norm), "batch_size": 128}, .25, peak)
    row = validation_row(progress, 2, .001, 0, {"total": 2.}, 768)
    assert row["grad_norm_before_clip"] == 10.
    assert row["gradient_clipping_rate"] == .5
    assert row["positions_per_second"] == 512
    assert row["gpu_memory_peak_bytes"] == 1024
    assert row["training"]["total"] == 40. and row["total"] == 2.
    assert "interval" not in progress


def test_completed_scratch_continuation(fixture):
    raw, resolver, _ = fixture
    cfg = raw["offline_scratch"]
    cfg.update(blocks=1, hidden=12, schedule={"rates": [.001]})
    sink = RecordingEventSink()

    def worker(plan, root, index, adapter, commit):
        return train(plan, resolver, root, device="cpu", mark=lambda *x: None,
                     control=lambda: None, sink=sink)

    def execute():
        with _test_authority():
            return scratch_run.run(compiled(raw, resolver), resolver, sink_factory=lambda root: sink,
                                   worker=worker, arena_action=lambda config: {})

    root = Path(execute()["lineage_root"])
    report = read_json(root / "report.json")
    parent = report["best_checkpoint"]
    raw["run_id"] += "-continue"
    cfg["arena"]["reference"] = "scratch/" + parent["checkpoint_id"]
    cfg["continue_sha256"] = "bad"
    with pytest.raises(ValueError, match="pinned"):
        compiled(raw, resolver)
    cfg["continue_sha256"] = parent["sha256"]
    assert execute()["state"] == "COMPLETED"
    assert read_json(root / "report.json") == report
    result = read_json(root / "continuation/report.json")
    assert result["step"] == report["best"]["step"] + 4
    assert result["best"]["loss"] <= report["best"]["loss"]
    assert result["optimizer_steps"] == 4
    assert result["continuation_parent"] == parent
    assert execute()["state"] == "COMPLETED"
    online = {"schema": operator_job.SCHEMA, "profile": "historical-v1", "run_id": "original-best",
              "parent": "scratch/best-validation", "self_play": {"board_mix": {"13": 1, "19": 1}}}
    assert compiled(online, resolver)["parent_checkpoint"] == parent


def mixed_fixture(runs, *, six=False):
    from gocube_golden.board_spec import BoardSpec
    from gocube_golden.golden2 import referee_contract
    raw = read_json(Path("configs/operator/v5-offline-9-16.json"))
    raw["run_id"] = "smoke"
    raw["offline_scratch"].update(batch_size=2, blocks=2, hidden=12, max_steps=4,
        validate_every=2, save_every=2, schedule={"rates": [.001], "warmup": 0})
    if six:
        raw["replay_sources"]["datasets"] = [
            dict(id=f"source{i}", weight=1, lineage_id=f"source{i}", topology="torus9",
                 board_size=9, komi=i+.5, target="golden-2") for i in range(1, 7)]
        raw["offline_scratch"].update(batch_size=128, max_steps=6)
    for source in raw["replay_sources"]["datasets"]:
        size, komi = source["board_size"], source["komi"]
        board = BoardSpec(size, size, komi)
        target = board.target_fingerprint(referee_contract(komi) if size == 16 or six else None)
        owner = runs / source["topology"] / "archive" / source["lineage_id"]
        atomic_write_json(owner / "manifest.json", dict(lineage_id=owner.name,
                          topology=source["topology"], status="ARCHIVED"))
        source["shards"] = []
        for index in range(4):
            obs = torch.zeros(1, *board.observation_shape)
            obs[:, 2] = obs[:, 4] = 1.
            obs[0, 0, index] = 1.
            obs[0, 4, index] = 0.
            legal = torch.ones(1, board.action_count, dtype=torch.bool)
            legal[0, index] = False
            game = dict(game_id=f"{size}-{komi}-{index}", observation=obs, actor_hash="fixture",
                contract=target, komi=komi, legal=legal, visits=legal.long(), pi=legal.float()/board.point_count,
                score=torch.tensor([-komi/board.score_scale]), z=torch.tensor([[0., 0., 1.]]),
                ownership=torch.full((1, board.point_count), 2, dtype=torch.long))
            path = owner / "replay" / f"{index}.pt"
            save_torch(path, dict(games=[game], contract=target, actor_hash="fixture"))
            source["shards"].append(dict(path=f"replay/{path.name}", sha256=file_sha256(path)))
    return raw


def test_offline_sources_resume_and_stream(tmp_path, monkeypatch):
    from gocube_golden.orchestrator_v2.replay_sources import prepare_offline
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    resolver = ArtifactResolver(tmp_path)
    plan = compiled(raw, resolver)
    assert plan["replay_sources"]["online"] == 0
    sink = RecordingEventSink()
    decisions = iter([None, "PAUSED"])
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["step"] == 1 and paused["state"] == "PAUSED"
    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", lambda *a, **kw: pytest.fail("cached index must not load tensors"))
        panels, _ = prepare_offline(plan, resolver, root, None)
    reader = panels["history"][1].games.reader
    for _, train_window, validation, test in panels.values():
        assert len(train_window) == 2 and len(validation) == len(test) == 1
        assert len({game["game_id"] for w in (train_window, validation, test) for game in w}) == 4
    assert reader.open.cache_info().currsize == 2
    _, result = cpu(plan, resolver, sink)
    assert result["state"] == "COMPLETED" and result["source_updates"] == {"history": 1, "dao16": 3}
    assert set(result["test"]["by_source"]) == {"history", "dao16"}
    assert all(set(v["by_source"]) == {"history", "dao16"} for v in result["validation"])
    assert not list((root / "replay").glob("*.pt"))
    assert not list((root / "selfplay").glob("*"))
    saved = torch.load(root / "checkpoints/S4.pt", weights_only=True)
    assert all(state["step"] == 4 for state in saved["optimizer_state_dict"]["state"].values())
    raw["replay_sources"]["online"] = 1
    with pytest.raises(ValueError, match="online=0"):
        operator_job.parse_job(raw)


def test_offline_new_simulations_selection_preserves_game_split(tmp_path):
    from gocube_golden.orchestrator_v2.replay_sources import prepare_offline
    from gocube_golden.orchestrator_v2.validation_batches import batches
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    for source in raw["replay_sources"]["datasets"]:
        owner = tmp_path / source["topology"] / "archive" / source["lineage_id"]
        for shard in source["shards"]:
            path = owner / shard["path"]
            contents = torch.load(path, weights_only=True)
            game = contents["games"][0]
            for key, value in list(game.items()):
                if isinstance(value, torch.Tensor):
                    game[key] = torch.cat([value, value], dim=0)
            game["visits"] *= 6
            game["new_simulations"] = torch.tensor([64, 400])
            game["inherited_visits"] = game["visits"].sum(1) - game["new_simulations"]
            save_torch(path, contents)
            shard["sha256"] = file_sha256(path)
    original, _ = cpu(compiled(raw, resolver), resolver, sink)
    raw["run_id"] = "filtered"
    cfg = raw["offline_scratch"]
    cfg.update(initial_checkpoint="smoke/S4", parameter_mode="full_finetune", required_new_simulations=400)
    unfiltered = compiled({**raw, "run_id": "all", "offline_scratch": {
        k: v for k, v in cfg.items() if k != "required_new_simulations"}}, resolver)
    panels_all, stats_all = prepare_offline(unfiltered, resolver, None, None)
    plan = compiled(raw, resolver)
    panels, stats = prepare_offline(plan, resolver, None, None)
    assert stats["positions"] * 2 == stats_all["positions"]
    assert stats["games"] == stats_all["games"]
    assert stats["dataset_fingerprint"] != stats_all["dataset_fingerprint"]
    for panel in panels:
        for w, all_w in zip(panels[panel][1:], panels_all[panel][1:]):
            assert [game["game_id"] for game in w] == [game["game_id"] for game in all_w]
            assert all(game["visits"][0].sum() > 400 for game in w)
            for _ in range(20):
                sampled = w.for_update(123, _ + 1)
                assert all(sampled[index]["new_simulations"][i] == 400
                           for index in range(len(sampled)) for i in range(len(sampled[index]["score"]))
                           if (sampled.cumulative[index] - len(sampled[index]["score"]) + i) in sampled.eligible)
            assert sum(n for _, n in batches(w, 2)) == w.positions
            assert all(game["new_simulations"][i] == 400
                       for pieces, _ in batches(w, 2) for game, a, b in pieces for i in range(a, b))
    root, result = cpu(plan, resolver, sink)
    assert result["state"] == "COMPLETED"
    assert not list((root / "replay").glob("*.pt"))
    assert result["dataset"]["positions"] == stats["positions"]



def test_offline_total_visits_filter_applies_only_to_selected_board(tmp_path):
    from gocube_golden.orchestrator_v2.replay_sources import prepare_offline
    from gocube_golden.orchestrator_v2.validation_batches import batches
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    for source in raw["replay_sources"]["datasets"]:
        if source["board_size"] != 9:
            continue
        owner = tmp_path / source["topology"] / "archive" / source["lineage_id"]
        for shard in source["shards"]:
            path = owner / shard["path"]
            contents = torch.load(path, weights_only=True)
            game = contents["games"][0]
            for key, value in list(game.items()):
                if isinstance(value, torch.Tensor):
                    game[key] = torch.cat([value, value, value], dim=0)
            # Includes a cheap search with large inherited root, at the exact
            # threshold; excludes a cheap search one visit below it.
            for i, n in enumerate((399, 400, 640)):
                game["visits"][i].zero_()
                legal = game["legal"][i].nonzero().flatten()
                game["visits"][i, legal[0]] = n
                game["pi"][i] = game["visits"][i].float() / n
            game["new_simulations"] = torch.tensor([64, 64, 640])
            game["inherited_visits"] = torch.tensor([335, 336, 0])
            save_torch(path, contents)
            shard["sha256"] = file_sha256(path)
    cpu(compiled(raw, resolver), resolver, sink)
    raw["run_id"] = "total-filtered"
    cfg = raw["offline_scratch"]
    cfg.update(initial_checkpoint="smoke/S4", parameter_mode="full_finetune",
               minimum_total_visits_by_board={"9": 400})
    plan = compiled(raw, resolver)
    panels, stats = prepare_offline(plan, resolver, None, None)
    assert stats["by_source"]["history"]["train"]["positions"] == 4
    assert stats["by_source"]["dao16"]["train"]["positions"] == 2
    assert stats["position_eligibility"]["minimum_total_visits_by_board"] == {"9": 400}
    for board, *windows in panels.values():
        for w in windows:
            for pieces, _ in batches(w, 2):
                for game, a, b in pieces:
                    if board.width == 9:
                        assert all(game["visits"][i].sum() >= 400 for i in range(a, b))
                    else:
                        assert "new_simulations" not in game
            if board.width == 9:
                for step in range(5):
                    sampled = w.for_update(123, step)
                    assert sampled.eligible is not None
                    assert sampled.positions == 2
            else:
                assert w.eligible is None
    _, result = cpu(plan, resolver, sink)
    assert result["state"] == "COMPLETED"
    assert result["dataset"]["positions"] == 12


def test_offline_komi_only_from_trained_v5(tmp_path):
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    original, _ = cpu(compiled(raw, resolver), resolver, sink)
    raw["run_id"] = "adapt"
    cfg = raw["offline_scratch"]
    cfg["parameter_mode"] = "komi_only"
    with pytest.raises(ValueError, match="initial_checkpoint"):
        compiled(raw, resolver)
    cfg["initial_checkpoint"] = "smoke/S0"
    with pytest.raises(ValueError, match="initialization metadata"):
        compiled(raw, resolver)
    cfg["initial_checkpoint"] = "smoke/S4"
    plan = compiled(raw, resolver)
    decisions = iter([None, "PAUSED"])
    _, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["step"] == 1
    root, result = cpu(plan, resolver, sink)
    assert result["trainable_parameters"] == 12 and result["initial_validation"]["total"] > 0
    before = torch.load(original / "checkpoints/S4.pt", weights_only=True)
    after = torch.load(root / "checkpoints/S4.pt", weights_only=True)
    assert {k for k, v in before["model_state_dict"].items()
            if not torch.equal(v, after["model_state_dict"][k])} == {"komi_input.weight"}
    adam = after["optimizer_state_dict"]
    for group in adam["param_groups"]:
        assert adam["state"][group["params"][0]]["step"] == (4 if group["name"] == "komi_input.weight" else 0)
    from gocube_golden.torus9_five_channel_training import OrdinaryTrainer
    opts = dict(seed=cfg["training_seed"], learning_rate=.0005, batch_size=2)
    for mode in ("komi_only", "full"):
        loaded = OrdinaryTrainer(root / "checkpoints/S4.pt", parameter_mode=mode, **opts)
        assert loaded.clock_origin["komi_input.weight"] == 4
        assert loaded.clock_origin["input_projection.weight"] == 0
        assert loaded.model.input_projection.weight.requires_grad == (mode == "full")
    frozen = next(g for g in adam["param_groups"] if g["name"] != "komi_input.weight")
    adam["state"][frozen["params"][0]]["exp_avg"].fill_(.1)
    bad = tmp_path / "bad.pt"
    save_torch(bad, after)
    with pytest.raises(ValueError, match="zero Adam moments"):
        OrdinaryTrainer(bad, **opts)


def test_mixed_komi_cosine_resume(tmp_path):
    from gocube_golden.orchestrator_v2.scratch_training import cosine_lr
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path, six=True)
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    cpu(compiled(raw, resolver), resolver, sink)
    cfg = raw["offline_scratch"]
    cfg.update(initial_checkpoint="smoke/S6", parameter_mode="komi_only", sampling="balanced_komi",
               schedule={"rates": [.001], "cosine_end": .00001}, validate_every=1)
    raw["run_id"] = "balanced"
    plan = compiled(raw, resolver)
    decisions = iter([None, "PAUSED"])
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["step"] == 1
    first = torch.load(root / "checkpoints/S1.pt", weights_only=True)
    assert sorted(first["progress"]["sampled_by_komi"].values()) == [21]*4 + [22]*2
    _, result = cpu(plan, resolver, sink)
    assert result["sampled_by_komi"] == {str(i+.5): 128 for i in range(1, 7)}
    rates = [row["lr"] for row in result["validation"]]
    assert rates[0] == .001 and rates[-1] == .00001
    assert all(a > b for a, b in zip(rates, rates[1:]))
    assert rates == [cosine_lr(.001, .00001, i, 6) for i in range(1, 7)]
    raw["run_id"] = "uninterrupted"
    other, _ = cpu(compiled(raw, resolver), resolver, sink)
    def weights(path):
        return torch.load(path / "checkpoints/S6.pt", weights_only=True)["model_state_dict"]
    expected = weights(other)
    assert all(torch.equal(t, expected[k]) for k, t in weights(root).items())
    cfg["batch_size"] = 5
    with pytest.raises(ValueError, match="balanced_komi"):
        operator_job.parse_job(raw)
    with pytest.raises(ValueError, match="cosine_end"):
        schedule({"rates": [.001], "cosine_end": .002})


@pytest.mark.parametrize("rates", [
    [1e-6, 1e-5, 2.5e-5, 2.5e-5, 1.5e-5, 5e-6],
    [1e-6, 2.5e-5, 1e-4, 1e-4, 5e-5, 1e-5],
])
def test_full_finetune_piecewise_lr(rates):
    from gocube_golden.orchestrator_v2.scratch_training import step_rate

    steps = [0, 2000, 4000, 16000, 20000, 24000]
    knots = [dict(step=step, lr=lr) for step, lr in zip(steps, rates)]
    cfg = schedule({"linear_knots": knots})
    assert schedule(cfg) == cfg
    assert [step_rate(cfg, step, 24000, 0) for step in steps] == rates
    for i in range(len(steps) - 1):
        middle = (steps[i] + steps[i + 1]) // 2
        assert step_rate(cfg, middle, 24000, 0) == pytest.approx((rates[i] + rates[i + 1]) / 2)
    assert step_rate(cfg, 1, 24000, 0) > rates[0]
    for invalid in (knots[1:], [knots[0], knots[0]], [knots[0], knots[2], knots[1]],
                    [knots[0], dict(step=3, lr=float("inf"))]):
        with pytest.raises(ValueError, match="linear"):
            schedule({"linear_knots": invalid})
    with pytest.raises(ValueError, match="linear"):
        schedule({"linear_knots": knots, "warmup": 8})


def test_full_finetune_six_komi_exact_resume_and_best_off_cadence(tmp_path, monkeypatch):
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer, linear_lr

    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path, six=True)
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    original, _ = cpu(compiled(raw, resolver), resolver, sink)
    raw["run_id"] = "warmup"
    cfg = raw["offline_scratch"]
    cfg.pop("arena", None)
    knots = [dict(step=0, lr=1e-6), dict(step=2, lr=1e-4), dict(step=6, lr=1e-5)]
    cfg.update(initial_checkpoint="smoke/S6", parameter_mode="full_finetune", sampling="balanced_komi",
               schedule={"linear_knots": knots}, validate_every=1, save_every=2, gradient_clip=1.)
    with pytest.raises(ValueError, match="linear"):
        operator_job.parse_job({**raw, "offline_scratch": {**cfg, "max_steps": 7}})
    plan = compiled(raw, resolver)
    assert operator_job.parse_job(raw) == operator_job.parse_job(operator_job.parse_job(raw))
    parent_file = original / "checkpoints/S6.pt"
    parent = torch.load(parent_file, weights_only=True)
    parent_hash = file_sha256(parent_file)
    trainer = ScratchTrainer(plan["offline_scratch"], "cpu", initial=parent_file)
    assert trainer.update == 0 and all(p.requires_grad for p in trainer.model.parameters())
    assert all(s["step"] == 0 and not s["exp_avg"].count_nonzero()
               for s in trainer.optimizer.state.values())
    assert all(torch.equal(v, parent["model_state_dict"][k])
               for k, v in trainer.model.state_dict().items())

    real_score = ScratchTrainer.score_split
    def controlled_score(self, *args, **kwargs):
        result = real_score(self, *args, **kwargs)
        if self.finetune:
            result["total"] = float(10 + abs(3 - self.update))
        return result
    monkeypatch.setattr(ScratchTrainer, "score_split", controlled_score)
    decisions = iter([None, "PAUSED"])
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["step"] == 1 and paused["state"] == "PAUSED"
    _, result = cpu(plan, resolver, sink)
    assert result["sampled_by_komi"] == {str(i+.5): 128 for i in range(1, 7)}
    assert [row["lr"] for row in result["validation"]] == [linear_lr(knots, step) for step in range(1, 7)]
    assert result["checkpoint"]["checkpoint_id"] == "S3"
    assert (root / "checkpoints/S3.pt").is_file() and not (root / "checkpoints/S0.pt").exists()
    assert result["trainable_parameters"] == sum(p.numel() for p in trainer.model.parameters())
    assert file_sha256(parent_file) == parent_hash
    raw["run_id"] = "short-warmup-repeat"
    other, repeated = cpu(compiled(raw, resolver), resolver, sink)
    for path in (root, other):
        saved = torch.load(path / "checkpoints/S6.pt", weights_only=True)
        assert all(v["step"] == 6 for v in saved["optimizer_state_dict"]["state"].values())
        assert any(not torch.equal(v, parent["model_state_dict"][k])
                   for k, v in saved["model_state_dict"].items() if k != "komi_input.weight")
    left, right = [torch.load(p / "checkpoints/S6.pt", weights_only=True) for p in (root, other)]
    assert all(torch.equal(v, right["model_state_dict"][k]) for k, v in left["model_state_dict"].items())
    for key, values in left["optimizer_state_dict"]["state"].items():
        assert all(torch.equal(v, right["optimizer_state_dict"]["state"][key][k]) for k, v in values.items())
    assert result["initial_validation"] == repeated["initial_validation"]
    assert deterministic_history(result["validation"]) == deterministic_history(repeated["validation"])


def test_full_finetune_continuation_keeps_adam_and_original_report(tmp_path, monkeypatch):
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    cpu(compiled(raw, resolver), resolver, sink)
    cfg = raw["offline_scratch"]
    raw["run_id"] = "finetune"
    cfg.pop("arena", None)
    cfg.update(initial_checkpoint="smoke/S4", parameter_mode="full_finetune",
               schedule={"linear_knots": [{"step": 0, "lr": .001}, {"step": 4, "lr": .0001}]},
               validate_every=1, save_every=1)
    real_score = ScratchTrainer.score_split
    def score(self, *args, **kwargs):
        result = real_score(self, *args, **kwargs)
        if self.finetune:
            result["total"] = float(10 + abs(3 - self.update))
        return result
    monkeypatch.setattr(ScratchTrainer, "score_split", score)
    def worker(plan, root, index, adapter, commit):
        return train(plan, resolver, root, device="cpu", mark=lambda *x: None,
                     control=lambda: None, sink=sink)
    def execute():
        with _test_authority():
            return scratch_run.run(compiled(raw, resolver), resolver, sink_factory=lambda root: sink,
                                   worker=worker, arena_action=lambda config: pytest.fail("unexpected Arena"))
    root = Path(execute()["lineage_root"])
    report = read_json(root / "report.json")
    parent = report["best_checkpoint"]
    assert parent["checkpoint_id"] == "S3"
    parent_path = root / parent["path"]
    saved = torch.load(parent_path, weights_only=True)
    raw["run_id"] += "-continue"
    cfg.update(continue_from="finetune/S3", continue_sha256=parent["sha256"],
               max_steps=4, schedule={"linear_knots": [{"step": 0, "lr": .0001},
                                                          {"step": 4, "lr": .00001}]})
    plan = compiled(raw, resolver)
    assert plan["reference"] == parent
    assert plan["continuation"]["identity"] == saved["metadata"]["identity"]
    trainer = ScratchTrainer(plan["offline_scratch"], "cpu")
    trainer.restore(saved, plan["continuation"]["identity"])
    assert trainer.update == 3
    assert all(v["step"] == 3 for v in trainer.optimizer.state.values())
    for key, value in trainer.optimizer.state_dict()["state"].items():
        assert all(torch.equal(tensor, saved["optimizer_state_dict"]["state"][key][name])
                   for name, tensor in value.items())
    cfg["continue_sha256"] = "wrong"
    with pytest.raises(ValueError, match="pinned"):
        compiled(raw, resolver)
    cfg["continue_sha256"] = parent["sha256"]
    assert execute()["state"] == "COMPLETED"
    assert read_json(root / "report.json") == report
    result = read_json(root / "continuation/report.json")
    assert result["step"] == 7 and result["optimizer_steps"] == 4
    assert result["best_checkpoint"] == parent
    assert result["arenas"] == []
    assert result["continuation_parent"] == parent
    assert file_sha256(parent_path) == parent["sha256"]
    assert result["validation"][0]["lr"] == .0001
    assert result["validation"][-1]["lr"] == .00001
    final = torch.load(root / "checkpoints/S7.pt", weights_only=True)
    assert all(value["step"] == 7 for value in final["optimizer_state_dict"]["state"].values())
    assert execute()["state"] == "COMPLETED"


def test_offline_temperature_guard_budget_and_fail_closed():
    from gocube_golden.orchestrator_v2.scratch_thermal import GpuThermalGuard, ThermalInterruption

    now = [0.]
    calls = []
    readings = iter((75, 85, 86))
    def sample():
        calls.append(now[0])
        return next(readings)
    guard = GpuThermalGuard(86, clock=lambda: now[0], sample=sample)
    for instant in (0., .2, .4, .501, .8):
        now[0] = instant
        guard.check()
    assert calls == [0., .501]
    now[0] = 1.002
    with pytest.raises(ThermalInterruption, match="86") as raised:
        guard.check()
    assert raised.value.evidence["temperature_c"] == 86

    def unavailable():
        raise ValueError("invalid sensor")
    with pytest.raises(ThermalInterruption, match="telemetry unavailable"):
        GpuThermalGuard(86, sample=unavailable).check()


def test_thermal_pause_returns_last_durable_cursor(tmp_path, monkeypatch):
    from gocube_golden.orchestrator_v2 import scratch_training
    from gocube_golden.orchestrator_v2.scratch_thermal import ThermalInterruption

    def no_initial_sample(self):
        pass
    def hot(*args, **kwargs):
        raise ThermalInterruption(limit=86, trip=86, measured=86, reason="hot")
    monkeypatch.setattr("gocube_golden.orchestrator_v2.scratch_thermal.GpuThermalGuard.check", no_initial_sample)
    monkeypatch.setattr(scratch_training, "_train", hot)
    plan = {"initial": {"checkpoint_id": "S1536"},
            "offline_scratch": {"gpu_temperature_limit_c": 86}}
    with _test_authority():
        def execute():
            return train(plan, None, tmp_path, device="cuda", mark=None, control=None, sink=None)
        early = execute()
        cursor = tmp_path / "runtime/current.json"
        atomic_write_json(cursor, {"checkpoint_id": "S1000"})
        resumed = execute()
    assert early["state"] == resumed["state"] == "THERMAL_PAUSED"
    assert early["step"] == 0 and early["checkpoint"]["checkpoint_id"] == "S1536"
    assert resumed["step"] == 1000 and resumed["checkpoint"] == read_json(cursor)


def test_offline_thermal_pause_round_trips_through_operator_resume(fixture):
    from gocube_golden.orchestrator_v2.operator_pause import RegisteredTraining, persist_shutdown_ready
    from gocube_golden.orchestrator_v2.pause import PausePaths
    from gocube_golden.orchestrator_v2.workflow import WorkflowRunner, WorkflowSpec

    raw, resolver, _ = fixture
    cfg = raw["offline_scratch"]
    cfg.update(blocks=1, hidden=10)
    del cfg["arena"]
    spec = operator_job.compile_job(raw, resolver=resolver)
    base = resolver.runs_root / "torus9"
    job = base / "orchestration/jobs/scratch"
    flow = base / "orchestration/workflows/scratch"
    atomic_write_json(job / "parameters.json", operator_job.parse_job(raw))
    atomic_write_json(job / "resolved.json", spec)
    atomic_write_json(job / "execution-commit.json", {"commit": production_entrypoint._entrypoint_code_identity()})
    (job / ".registration.lock").touch()
    paths = PausePaths(base / "active/scratch")
    sink = RecordingEventSink()
    hot = {"limit_c": 86, "trip_c": 86, "temperature_c": 86, "reason": "GPU too hot"}

    def worker(plan, root, index, adapter, commit):
        calls = iter([None, "PAUSED"])
        outcome = train(plan, adapter.resolver, root, device="cpu", mark=lambda *x: None,
                        control=lambda: next(calls) if index == 0 else None, sink=sink)
        if index == 0:
            assert outcome["checkpoint"]["checkpoint_id"] == "S1"
            return dict(outcome, state="THERMAL_PAUSED", thermal=hot)
        assert index == 1
        return outcome

    def action(config, **kwargs):
        return scratch_run.run(config, resolver, sink_factory=lambda _: sink, arena_action=None, worker=worker)

    runner = WorkflowRunner(WorkflowSpec.from_dict(spec["workflow"]), root=flow,
                            handlers={"continuous_training": action})
    with _test_authority():
        assert runner.run()["state"] == "PAUSED"
        state = read_json(paths.state)
        assert state["pause"]["thermal"] == hot
        assert state["pause"]["generation"] == 1
        assert persist_shutdown_ready(paths, flow)["id"] == state["pause"]["id"]
        control = RegisteredTraining(raw, resolver.runs_root)
        assert control.status()["state"] == "PAUSED"
        assert control.authorize_resume() is None
        assert runner.run()["state"] == "COMPLETED"
        assert read_json(paths.state)["active_generation"] == 4


def test_mapped_replay_bound_and_stamp(tmp_path):
    from gocube_golden.orchestrator_v2.replay_sources import ShardReader

    paths = [tmp_path / f"{i}.pt" for i in range(3)]
    for path in paths:
        save_torch(path, {"games": [torch.arange(5)]})
    pins = [(path, file_sha256(path)) for path in paths]
    reader = ShardReader(mapped_bytes=paths[0].stat().st_size)
    original = reader.open(*pins[0])
    for pin in pins[1:]:
        reader.open(*pin)
    assert len(reader.store.mapped) == 1 and reader.store.remaining == 0
    assert reader.open(*pins[0]) is original
    import weakref
    ref = weakref.ref(original["games"][0])
    del original
    for pin in pins[1:]:
        reader.open(*pin)
    # Replace the fixture inode to exercise SHA on a cold outer-cache miss.
    paths[0].unlink()
    save_torch(paths[0], {"games": [torch.arange(6)]})
    with pytest.raises(ValueError, match="SHA mismatch"):
        reader.open(*pins[0])
    del reader
    assert ref() is None


def test_offline_mapped_resume_matches_streamed_training(tmp_path):
    from gocube_golden.b64_perf_audit import exact_equal
    from gocube_golden.orchestrator_v2.replay_sources import prepare_offline, quotas
    from gocube_golden.orchestrator_v2.board_mix import BoardMix
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    from gocube_golden.training_profile import Collector

    torch.set_num_threads(1)
    resolver = ArtifactResolver(tmp_path)
    plan = compiled(mixed_fixture(tmp_path), resolver)
    cfg = plan["offline_scratch"]
    streamed, dataset = prepare_offline(plan, resolver, None, None, reuse=False)
    mapped, other = prepare_offline(plan, resolver, None, None)
    assert dataset == other
    left, right = (ScratchTrainer(cfg, "cpu") for _ in range(2))
    sources = BoardMix({}, quotas(plan["replay_sources"], 4)).schedule()
    with _test_authority():
        for step, name in enumerate(sources, 1):
            def run(trainer, panels):
                board, window, _, _ = panels[name]
                with Collector(timings=False, capture_positions=True).activate() as collector:
                    metrics = trainer.step(window.for_update(trainer.seed, step), board=board)
                return collector.positions, metrics

            assert run(left, streamed) == run(right, mapped)
            assert exact_equal(left.model.state_dict(), right.model.state_dict())
            assert exact_equal(left.optimizer.state_dict(), right.optimizer.state_dict())
            for a, b in zip(left.model.parameters(), right.model.parameters()):
                assert exact_equal(a.grad, b.grad)
    sink = RecordingEventSink()
    decisions = iter([None, "PAUSED"])
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["state"] == "PAUSED"
    _, completed = cpu(plan, resolver, sink)
    saved = torch.load(root / "checkpoints/S4.pt", weights_only=True)
    assert completed["state"] == "COMPLETED"
    assert exact_equal(left.model.state_dict(), saved["model_state_dict"])
    assert exact_equal(left.optimizer.state_dict(), saved["optimizer_state_dict"])
    assert saved["sampler"] == [left.seed, 5]


def test_offline_profile_rejects_live_or_unsafe_output(tmp_path):
    from gocube_golden.orchestrator_v2.offline_profile import profile

    runs = tmp_path / "runs"
    root = runs / "torus9/active/sample"
    atomic_write_json(root / "runtime/state.json", {"state": "RUNNING"})
    for output, error in [(root / "profile", "outside runs"), (tmp_path / "out", "completed run")]:
        with pytest.raises(ValueError, match=error):
            profile({"run": str(root), "output": str(output)}, ArtifactResolver(runs), check=True)
        assert not output.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned CUDA transport")
def test_offline_packed_transfer_retains_live_views():
    from gocube_golden.orchestrator_v2.offline_profile import PackedTransfer

    transfer = PackedTransfer()
    retained = []
    for count in (128, 3, 1, 31, 3):
        game = {
            "observation": torch.arange(count * 5 * 81).float().view(count, 5, 81),
            "pi": torch.arange(count * 82).float().view(count, 82),
            "z": torch.arange(count * 3).float().view(count, 3),
            "ownership": torch.arange(count * 81).view(count, 81),
            "score": torch.arange(count).float(),
        }
        packed = transfer([(game, i) for i in reversed(range(count))], torch.device("cuda"))
        retained.append((game, packed))
    for game, packed in retained:
        for name, value in game.items():
            assert packed[name].dtype == value.dtype
            assert torch.equal(packed[name].cpu(), value.flip(0))


def test_offline_validation_size_is_independent(fixture):
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    from gocube_golden.orchestrator_v2.scratch_benchmark import synthetic_window

    raw, resolver, _ = fixture
    cfg = compiled(raw, resolver)["offline_scratch"]
    trainer = ScratchTrainer(cfg, "cpu")
    window = synthetic_window()
    marks = []
    with pytest.raises(ValueError, match="validation batch size"):
        trainer.score_split(window, "validation", lambda *args: None, validation_batch_size=0)
    trainer.score_split(window, "validation", lambda *args: marks.append(args), validation_batch_size=7)
    assert marks == [("validation", 896, 1024)]
    assert trainer.batch_size == 2 and trainer.update == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training CUDA graph")
def test_offline_graphs_follow_live_adam(tmp_path):
    from gocube_golden.b64_speedup_comparison import state_hash
    from gocube_golden.orchestrator_v2.replay_sources import prepare_offline
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    from gocube_golden.orchestrator_v2.training_graphs import TrainingGraphs

    torch.set_num_threads(1)
    resolver = ArtifactResolver(tmp_path)
    plan = compiled(mixed_fixture(tmp_path), resolver)
    cfg = plan["offline_scratch"]
    panels, _ = prepare_offline(plan, resolver, None, None)
    eager, replay = (ScratchTrainer(cfg, "cuda") for _ in range(2))
    replay.training_graphs = TrainingGraphs()
    with _test_authority():
        for step in range(1, 7):
            board, window, val, _ = list(panels.values())[step % 2]
            games = window.for_update(eager.seed, step)
            assert eager.step(games, board=board) == replay.step(games, board=board)
            for state in (lambda t: t.model.state_dict(), lambda t: t.optimizer.state_dict(),
                          lambda t: [p.grad for p in t.model.parameters()]):
                assert state_hash(state(eager)) == state_hash(state(replay))
            assert eager.score_split(val, "validation", print, board=board) == replay.score_split(
                val, "validation", print, board=board)
    assert replay.training_graphs.replays >= 6
    assert sum(not v for _, v in replay.training_graphs.entries) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="asynchronous validation")
def test_validation_slices_preserve_order_and_tail():
    from gocube_golden.orchestrator_v2.validation_batches import batches, ValidationTransfer

    transfer = ValidationTransfer(torch.device("cuda"), 7)
    games = []
    for n in (1, 8, 0, 19, 3):
        base = torch.arange(n) + 100 * len(games)
        games.append({"score": base.float(), "z": base[:, None].expand(n, 3).float(),
                      "pi": base.float()[:, None], "ownership": base[:, None],
                      "observation": base[:, None, None].float()})
    retained = [transfer(pieces, n) for pieces, n in batches(games, 7)]
    assert [len(b["score"]) for b in retained] == [7, 7, 7, 7, 3]
    for k in games[0]:
        expected = torch.cat([g[k] for g in games])
        got = torch.cat([batch[k] for batch in retained]).cpu()
        assert got.dtype == expected.dtype
        assert torch.equal(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="V5 graph resume")
def test_v5_cuda_auto_resume_and_nonfinite(tmp_path):
    from gocube_golden.b64_speedup_comparison import state_hash
    from gocube_golden.orchestrator_v2.replay_sources import prepare_offline
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer, Checkpoints
    from gocube_golden.torus9_five_channel_training import OrdinaryReplayWindow

    torch.set_num_threads(1)
    resolver = ArtifactResolver(tmp_path)
    plan = compiled(mixed_fixture(tmp_path, six=True), resolver)
    cfg = dict(plan["offline_scratch"], parameter_mode="full_finetune", sampling="uniform")
    panels, _ = prepare_offline(plan, resolver, None, None)
    board, window, val, _ = next(iter(panels.values()))
    full = OrdinaryReplayWindow.from_games([val[0]] * 129)
    eager, fast = (ScratchTrainer(cfg, "cuda") for _ in range(2))
    fast.enable_fast_paths(cfg, 4999)
    assert fast.training_graphs is None
    fast.enable_fast_paths(cfg, 5001)
    root = tmp_path / "isolated"
    (root / "checkpoints").mkdir(parents=True)
    (root / "runtime").mkdir()
    atomic_write_json(root / "manifest.json", {"checkpoint_hashes": {}})
    atomic_write_json(root / "split.json", {})
    store = Checkpoints(root, cfg, {"fixture": True})

    with _test_authority():
        for step in range(1, 5):
            games = window.for_update(eager.seed, step)
            assert eager.step(games, board=board) == fast.step(games, board=board)
            assert state_hash(eager.model.state_dict()) == state_hash(fast.model.state_dict())
            assert state_hash(eager.optimizer.state_dict()) == state_hash(fast.optimizer.state_dict())
            assert fast.score_split(full, "validation", print, board=board) == eager.score_split(
                full, "validation", print, board=board)
            if step == 2:
                assert fast.training_graphs.replays == 4
                store.save(fast, {})
                checkpoint = torch.load(root / store.last["path"], map_location="cpu", weights_only=True)
                fast.restore(checkpoint, {"fixture": True})
                assert fast.training_graphs is None
                fast.enable_fast_paths(cfg, 5000)
        assert fast.training_graphs.replays == 4
        bad = dict(games[0], score=torch.full_like(games[0]["score"], float("nan")))
        before = state_hash(fast.optimizer.state_dict())
        with pytest.raises(FloatingPointError, match="Nonfinite ordinary loss"):
            fast.step(OrdinaryReplayWindow.from_games([bad]), board=board)
        assert fast.update == 4 and state_hash(fast.optimizer.state_dict()) == before


def test_katago_nbt_mixed_sources_pause_resume(tmp_path):
    from gocube_golden.torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID
    from gocube_golden.model_factory import load_model, inference_board_model
    from gocube_golden.board_spec import BoardSpec

    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    cfg = raw["offline_scratch"]
    cfg.update(architecture_id=KATAGO_NBT_ARCHITECTURE_ID, blocks=5, hidden=192,
               schedule={"linear_knots": [{"step": 0, "lr": .001}, {"step": 4, "lr": .0001}]})
    for source in raw["replay_sources"]["datasets"]:
        source["weight"] = 1
    resolver = ArtifactResolver(tmp_path)
    plan = compiled(raw, resolver)
    sink = RecordingEventSink()
    decisions = iter([None, "PAUSED"])
    import random
    torch.manual_seed(1234)
    random.seed(1234)
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["step"] == 1 and paused["state"] == "PAUSED"
    _, report = cpu(plan, resolver, sink)
    assert report["state"] == "COMPLETED" and report["source_updates"] == {"history": 2, "dao16": 2}
    history = json.loads((root / "metrics/validation.json").read_text())
    assert history == report["validation"]
    for split in [*history, report["test"]]:
        assert set(split["by_condition"]) == {"9@1.5", "16@6.5"}
        for key, source in (("9@1.5", "history"), ("16@6.5", "dao16")):
            row = split["by_condition"][key]
            assert row["positions"] > 0
            assert row["brier"] == row["brier_area"]
            for metric in ("brier", "brier_area", "brier_wdl"):
                assert row[metric] == pytest.approx(split["by_source"][source][metric])
        assert split["total"] == pytest.approx(sum(
            split[k] for k in ("policy", "wdl", "score", "ownership", "area_nll", "mlv_nll")))
    assert read_json(root / "manifest.json")["parent_checkpoint"] is None
    saved = torch.load(root / "checkpoints/S4.pt", weights_only=True)
    assert all(state["step"] == 4 for state in saved["optimizer_state_dict"]["state"].values())
    assert saved["sampler"] == [cfg["training_seed"], 5]
    assert saved["metadata"]["architecture_id"] == KATAGO_NBT_ARCHITECTURE_ID
    assert saved["metadata"]["learning_rate"] == .0001
    model = load_model(saved)
    for n in (9, 13, 16, 19):
        view = inference_board_model(model, BoardSpec(n, n, 5.5))
        obs = torch.zeros(1, 5, n*n)
        obs[:, 2] = obs[:, 4] = 1.
        with torch.no_grad():
            policy, wdl = view(obs)
        assert policy.shape == (1, n*n+1) and wdl.shape == (1, 3)
        assert torch.isfinite(policy).all() and torch.isfinite(wdl).all()
    assert not list((root / "replay").glob("*.pt"))

    # The interrupted path must be exactly equivalent to an uninterrupted run.
    import copy
    uninterrupted = copy.deepcopy(raw)
    uninterrupted["run_id"] = "katago-uninterrupted"
    torch.manual_seed(1234)
    random.seed(1234)
    direct_root, direct_report = cpu(compiled(uninterrupted, resolver), resolver, RecordingEventSink())
    assert direct_report["state"] == "COMPLETED"
    direct = torch.load(direct_root / "checkpoints/S4.pt", weights_only=True)
    assert saved["metadata"]["model_hash"] == direct["metadata"]["model_hash"]
    assert saved["sampler"] == direct["sampler"]
    for name, value in saved["model_state_dict"].items():
        assert torch.equal(value, direct["model_state_dict"][name])
    for i, source_state in saved["optimizer_state_dict"]["state"].items():
        for key, value in source_state.items():
            assert torch.equal(value, direct["optimizer_state_dict"]["state"][i][key])
    assert torch.equal(saved["torch_rng"], direct["torch_rng"])
    assert saved["python_rng"] == direct["python_rng"]

    winner = "S4"
    online = {"schema": operator_job.SCHEMA, "profile": "historical-v1",
              "run_id": "katago-online-check", "parent": "smoke/" + winner,
              "self_play": {"board_mix": {"13": 1, "19": 1}}}
    assert production_entrypoint.launch_operator_job(online, runs_root=tmp_path, check_only=True)["state"] == "VALIDATED"

    frozen = read_json(Path("configs/operator/sequence-example.json"))["sequence"][1]["job"]
    frozen.update(run_id="katago-frozen-check", parent="smoke/S4")
    frozen["self_play"].update(board_mix={"16": 1})
    checked = production_entrypoint.launch_operator_job(frozen, runs_root=tmp_path, check_only=True)
    assert checked["state"] == "VALIDATED"
    assert checked["resolved"]["workflow"]["steps"][0]["action"] == "frozen_collection"
    assert checked["resolved"]["workflow"]["steps"][0]["config"]["architecture_id"] == KATAGO_NBT_ARCHITECTURE_ID

    arena = {"schema": operator_job.SCHEMA, "run_id": "katago-arena-check",
             "arenas": [{"id": "pair", "candidate": "smoke/S4", "reference": "smoke/S2",
                         "referee": "golden-2", "board_size": 19, "komi": 5.5,
                         "games": 192, "mcts_simulations": 64, "master_seed": 18}]}
    checked = production_entrypoint.launch_operator_job(arena, runs_root=tmp_path, check_only=True)
    assert checked["state"] == "VALIDATED"


def test_katago_nbt_rejects_wrong_width(tmp_path):
    from gocube_golden.torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID

    raw = mixed_fixture(tmp_path)
    raw["offline_scratch"].update(architecture_id=KATAGO_NBT_ARCHITECTURE_ID,
                                  blocks=5, hidden=128)
    with pytest.raises(ValueError, match="requires 5 blocks, width 192"):
        operator_job.parse_job(raw)


@pytest.mark.parametrize("architecture", ["v5", "nbt", "nbt-legacy"])
def test_offline_adam_handoff_new_data_and_resume(tmp_path, architecture, monkeypatch):
    from copy import deepcopy
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    from gocube_golden.torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID

    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    cfg = raw["offline_scratch"]
    if architecture != "v5":
        cfg.update(architecture_id=KATAGO_NBT_ARCHITECTURE_ID, blocks=5, hidden=192)
    future = deepcopy(raw["replay_sources"]["datasets"][1:])
    raw["replay_sources"]["datasets"] = raw["replay_sources"]["datasets"][:1]
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    with monkeypatch.context() as patch:
        if architecture == "nbt-legacy":
            from gocube_golden.katago_nbt import KataGoNBT5Torus
            from gocube_golden.torus9_m137_5ch import MultiValueGraphNet
            patch.setattr(KataGoNBT5Torus, "search_mode", MultiValueGraphNet.search_mode)
        original, _ = cpu(compiled(raw, resolver), resolver, sink)
    parent_file = original / "checkpoints/S4.pt"
    parent_hash = file_sha256(parent_file)
    parent = torch.load(parent_file, weights_only=True)

    raw["run_id"] = "handoff"
    raw["replay_sources"]["datasets"] = future
    cfg.update(initial_checkpoint="smoke/S4", parameter_mode="full_finetune",
               preserve_adam=True, schedule={"linear_knots": [
                   {"step": 0, "lr": .00002}, {"step": 4, "lr": .00001}]})
    cfg["split"]["seed"] += 1
    plan = compiled(raw, resolver)
    origin = plan["adam_clock_origin"]
    assert set(origin.values()) == {4}
    trainer = ScratchTrainer(plan["offline_scratch"], "cpu", initial=parent_file)
    assert trainer.update == 0 and trainer.clock_origin == origin
    assert trainer.model.architecture_config == parent["metadata"]["architecture_config"]
    assert all(p.requires_grad for p in trainer.model.parameters())
    assert all(torch.equal(p, parent["model_state_dict"][k])
               for k, p in trainer.model.state_dict().items())
    assert all(group["lr"] == .00002 for group in trainer.optimizer.param_groups)
    for key, state in trainer.optimizer.state_dict()["state"].items():
        assert all(torch.equal(v, parent["optimizer_state_dict"]["state"][key][k])
                   for k, v in state.items())

    decisions = iter([None, "PAUSED"])
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["step"] == 1
    pause = torch.load(root / "checkpoints/S1.pt", weights_only=True)
    assert pause["metadata"]["adam_clock_origin"] == origin
    assert pause["metadata"]["optimizer_step"] == 1
    assert all(state["step"] == 5 for state in pause["optimizer_state_dict"]["state"].values())
    bad = deepcopy(pause)
    name = next(iter(origin))
    bad["metadata"]["adam_clock_origin"][name] += 1
    bad["optimizer_state_dict"]["state"][0]["step"] += 1
    with pytest.raises(ValueError, match="origin differs"):
        trainer.restore(bad, pause["metadata"]["identity"], expected_origin=origin)
    _, result = cpu(plan, resolver, sink)
    assert result["state"] == "COMPLETED" and result["step"] == 4
    assert result["dataset"]["dataset_fingerprint"] != read_json(original / "dataset.json")["dataset_fingerprint"]
    final = torch.load(root / "checkpoints/S4.pt", weights_only=True)
    assert final["metadata"]["adam_clock_origin"] == origin
    assert final["metadata"]["architecture_config"] == parent["metadata"]["architecture_config"]
    assert all(state["step"] == 8 for state in final["optimizer_state_dict"]["state"].values())
    assert file_sha256(parent_file) == parent_hash

    raw["run_id"] = "handoff-repeat"
    other, _ = cpu(compiled(raw, resolver), resolver, sink)
    repeat = torch.load(other / "checkpoints/S4.pt", weights_only=True)
    assert all(torch.equal(v, repeat["model_state_dict"][k])
               for k, v in final["model_state_dict"].items())
    for key, state in final["optimizer_state_dict"]["state"].items():
        assert all(torch.equal(v, repeat["optimizer_state_dict"]["state"][key][k])
                   for k, v in state.items())

    cfg["initial_checkpoint"] = "handoff/S4"
    raw["run_id"] = "handoff-third"
    third = compiled(raw, resolver)
    assert set(third["adam_clock_origin"].values()) == {8}
    cfg["adam"]["beta2"] = .95
    with pytest.raises(ValueError, match="hyperparameters"):
        compiled(raw, resolver)
    cfg["adam"]["beta2"] = .999
    # Even a valid-shaped corrupted moments payload must fail the actual loader.
    corrupted = deepcopy(final)
    corrupted["optimizer_state_dict"]["state"][0]["exp_avg_sq"].fill_(-1)
    bad_file = tmp_path / "corrupted-adam.pt"
    save_torch(bad_file, corrupted)
    with pytest.raises(ValueError, match="moment exp_avg_sq"):
        ScratchTrainer(third["offline_scratch"], "cpu", initial=bad_file)
    cfg["preserve_adam"] = "yes"
    with pytest.raises(ValueError, match="boolean"):
        operator_job.parse_job(raw)
    cfg["preserve_adam"] = True
    cfg["parameter_mode"] = "komi_only"
    with pytest.raises(ValueError, match="full_finetune"):
        operator_job.parse_job(raw)


def test_offline_adam_handoff_from_frozen_v5(tmp_path):
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    resolver = ArtifactResolver(tmp_path)
    sink = RecordingEventSink()
    cpu(compiled(raw, resolver), resolver, sink)
    cfg = raw["offline_scratch"]
    raw["run_id"] = "adapt-handoff"
    cfg.update(initial_checkpoint="smoke/S4", parameter_mode="komi_only")
    adapted, _ = cpu(compiled(raw, resolver), resolver, sink)
    raw["run_id"] = "unfreeze-handoff"
    cfg.update(initial_checkpoint="adapt-handoff/S4", parameter_mode="full_finetune",
               preserve_adam=True)
    plan = compiled(raw, resolver)
    trainer = ScratchTrainer(plan["offline_scratch"], "cpu", initial=adapted / "checkpoints/S4.pt")
    origin = trainer.clock_origin
    assert origin["komi_input.weight"] == 4
    assert set(v for k, v in origin.items() if k != "komi_input.weight") == {0}
    assert all(p.requires_grad for p in trainer.model.parameters())
    root, _ = cpu(plan, resolver, sink)
    saved = torch.load(root / "checkpoints/S4.pt", weights_only=True)
    for group in saved["optimizer_state_dict"]["param_groups"]:
        assert saved["optimizer_state_dict"]["state"][group["params"][0]]["step"] == (
            8 if group["name"] == "komi_input.weight" else 4)


def test_restnet_mixed_sources_pause_resume(tmp_path):
    from gocube_golden.torus9_m137_5ch import RESTNET_ARCHITECTURE_ID
    from gocube_golden.model_factory import load_model, inference_board_model
    from gocube_golden.board_spec import BoardSpec
    torch.set_num_threads(1)
    raw = mixed_fixture(tmp_path)
    raw["offline_scratch"].update(architecture_id=RESTNET_ARCHITECTURE_ID,
                                  blocks=6, hidden=256)
    raw["replay_sources"]["datasets"][0]["weight"] = 1
    raw["replay_sources"]["datasets"][1]["weight"] = 1
    resolver = ArtifactResolver(tmp_path)
    plan = compiled(raw, resolver)
    sink = RecordingEventSink()
    decisions = iter([None, "PAUSED"])
    root, paused = cpu(plan, resolver, sink, lambda: next(decisions))
    assert paused["step"] == 1 and paused["state"] == "PAUSED"
    _, report = cpu(plan, resolver, sink)
    assert report["state"] == "COMPLETED" and report["source_updates"] == {"history": 2, "dao16": 2}
    assert read_json(root / "manifest.json")["parent_checkpoint"] is None
    saved = torch.load(root / "checkpoints/S4.pt", weights_only=True)
    assert all(state["step"] == 4 for state in saved["optimizer_state_dict"]["state"].values())
    model = load_model(saved)
    for n in (9, 13, 16, 19):
        view = inference_board_model(model, BoardSpec(n, n, 5.5))
        obs = torch.zeros(1, 5, n*n)
        obs[:, 2] = obs[:, 4] = 1.
        with torch.no_grad():
            p, v = view(obs)
        assert p.shape == (1, n*n+1) and v.shape == (1, 3)
        assert torch.isfinite(p).all() and torch.isfinite(v).all()
    assert not list((root / "replay").glob("*.pt"))


def test_legacy_nbt_scratch_initial_and_restore_preserve_search(tmp_path):
    from gocube_golden.model_factory import model_metadata
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    from gocube_golden.torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID

    raw = mixed_fixture(tmp_path)
    raw["offline_scratch"].update(architecture_id=KATAGO_NBT_ARCHITECTURE_ID, blocks=5, hidden=192)
    cfg = compiled(raw, ArtifactResolver(tmp_path))["offline_scratch"]
    original = ScratchTrainer(cfg, "cpu")
    original.model.search_mode = "primary-at-1.5-else-area-tail-v1"
    meta = dict(model_metadata(original.model), optimizer_step=0, identity={},
                initialization_seed=cfg["initialization_seed"], learning_rate=original.learning_rate)
    path = tmp_path / "legacy.pt"
    payload = dict(metadata=meta, model_state_dict=original.model.state_dict())
    torch.save(payload, path)
    assert ScratchTrainer(cfg, "cpu", initial=path).model.use_direct_wdl

    import random
    trainer = ScratchTrainer(cfg, "cpu")
    assert not trainer.model.use_direct_wdl
    payload.update(optimizer_state_dict=original.optimizer.state_dict(), sampler=[trainer.seed, 1],
                   python_rng=random.getstate(), torch_rng=torch.get_rng_state(), cuda_rng=None, progress={})
    trainer.restore(payload, {})
    assert trainer.model.use_direct_wdl
    assert model_hash(trainer.model) == meta["model_hash"]
