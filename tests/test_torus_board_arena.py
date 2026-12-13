"""Model vs model Arena with synthetic weights and isolated evaluation directories."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gocube_golden.artifact_graph import EffectiveConfig
from gocube_golden.board_spec import BoardSpec, TORUS9
from gocube_golden.model_factory import model_metadata, new_model
from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.notifications import RecordingEventSink
from gocube_golden.orchestrator_v2 import ArenaRunner, operator_job as job
from gocube_golden.orchestrator_v2.continuous_training import ContinuousTrainingConfig
from gocube_golden.orchestrator_v2.execution_permit import _test_authority
from gocube_golden.orchestrator_v2.production_entrypoint import _standalone_arena_request, launch_operator_job
from gocube_golden.orchestrator_v2.topology_binding import get_topology_binding
from gocube_golden.provenance import file_sha256
from gocube_golden.rules import prepare_legal_actions
from gocube_golden.run_storage import topology_for_profile
from gocube_golden.state import PASS
from gocube_golden.torus9_m137_5ch import KOMI_ARCHITECTURE_ID, SIZE_ARCHITECTURE_ID
from test_offline_scratch import register
from tools.arena_profiles import get_profile
from test_orchestrator_v2_arena_runner import _resolved, SHA_A
from test_torus9_m137_5ch_arena import _checkpoint


def config(board):
    return EffectiveConfig(topology=board.name, compatibility={"input_channels": 5},
                           self_play={"komi": board.komi}, training={}, replay={}, execution={})


def synthetic_node(tmp_path, lineage, board=TORUS9, *, architecture_id=None):
    node = _resolved(tmp_path, lineage, 1, SHA_A)
    model = new_model(hidden=8, blocks=1, board=board, architecture_id=architecture_id)
    with torch.no_grad():
        model.pass_policy.bias.fill_(50)
    meta = model_metadata(model)
    torch.save({"metadata": meta, "model_state_dict": model.state_dict()}, node.path)
    digest = file_sha256(node.path)
    node.path.with_suffix(".metadata.json").write_text(json.dumps({**meta, "artifact_sha256": digest}))
    ref = replace(node.ref, topology=board.name, sha256=digest)
    return replace(node, node=replace(node.node, checkpoint=ref),
                   effective_config=SimpleNamespace(config=config(board)))


def match(size):
    return {"schema": job.SCHEMA, "run_id": "matches", "arenas": [
        {"id": "match", "candidate": "a/M250", "reference": "b/M250", "board_size": size,
         "mcts_simulations": 2, "games": 2, "small_diagnostic": True, "tree_reuse": True}]}


@pytest.mark.parametrize("size,referee", [
    (13, "default"), (16, "default"), (19, "default"),
    (9, "golden-2"), (13, "golden-2"), (16, "golden-2"), (19, "golden-2"),
])
def test_operator_to_cpu_worker_and_result(tmp_path, size, monkeypatch, referee):
    monkeypatch.setenv("AZ_ORCHESTRATOR_RUNTIME_ROOT", str(tmp_path / "execution"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    for line in ("a", "b"):
        register(tmp_path, name=line)
    resolver = ArtifactResolver(tmp_path)
    raw = match(size)
    if referee == "golden-2":
        raw["arenas"][0].update(referee=referee, komi=3.5)
    normalized = job.parse_job(raw)
    assert job.parse_job(normalized) == normalized
    step, = launch_operator_job(raw, runs_root=tmp_path, check_only=True)["resolved"]["workflow"]["steps"]
    plan = step["config"]
    assert "execution_code_commit" in plan
    plan["arena_config"].update(device="cpu", workers=1, games_per_worker=2, inference_batch_rows=2)
    request = _standalone_arena_request(plan, resolver)
    name = f"torus{size}"
    assert request.evaluation_topology == topology_for_profile(request.profile) == name
    identity = ArenaRunner._identity(request)
    if size != 9:
        assert request.startset.id == name + "-evaluation-starts-v2"
        assert identity.scientific_contract["policy_size"] == size**2 + 1
        with pytest.raises(ValueError, match="startset"):
            replace(request, startset=get_topology_binding("torus9").arena_startset(master_seed=request.master_seed, games=2))
    assert get_profile(request.profile).referee == "golden-2"
    assert identity.scientific_contract["tree_reuse"]
    assert identity.scientific_contract["simulations"] == 2
    assert identity.scientific_contract["watchdog"] == (1000 * size**2 + 80) // 81
    assert identity.candidate.topology == identity.reference.topology == "torus9"
    sink = RecordingEventSink()
    runner = ArenaRunner(runs_root=tmp_path, event_sink=sink)
    with _test_authority(code_identity=request.execution_code_commit):
        result = runner.run(request)
    output = result.output_dir
    assert output.parent == tmp_path / name / "evaluations"
    assert [e.topology for e in sink.events] == [name, name]
    report = "result.json" if size == 9 else "summary.json"
    assert Path(sink.events[-1].payload["evaluation_report"]) == output / report
    summary = json.loads((output / "summary.json").read_text())
    if size != 9:
        assert summary["board_size"] == size
    assert summary["validity"] == "VALID"
    assert summary["W/L/D"] == [1, 1, 0]
    rows = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert {r["candidate_black"] for r in rows} == {True, False}
    assert rows[0]["start_trace"] == rows[1]["start_trace"]
    for row in rows:
        if referee == "golden-2":
            assert row["komi"] == row["referee"]["komi"] == 3.5
            assert row["referee"] == summary["referee"] == identity.scientific_contract["referee"]
            assert row["rules_fingerprint"] == identity.scientific_contract["rules_fingerprint"]
            assert len(row["formal_area"]) == size**2
            assert not summary["historical_golden_elo"]
        assert len(row["final_board"]) == size**2
        assert row["topology_fingerprint"] == BoardSpec(size, size, 1.5).graph.fingerprint
        if size != 9:
            assert row["topology_fingerprint"] == identity.scientific_contract["topology_fingerprint"]
        assert [m["action"] for m in row["action_trace"]] == [PASS, PASS]


@pytest.mark.parametrize("size", [13, 16, 19])
def test_native_and_transferred_models(tmp_path, size):
    board = BoardSpec(size, size, 1.5)
    binding = get_topology_binding(board.name)
    profile = get_profile(binding.default_arena_profile(config(board)))
    assert profile.observation_shape == (5, size**2)
    starts = list(profile.select_starts(42, 8, komi=1.5))
    assert starts == list(profile.select_starts(42, 8, komi=1.5))
    assert [len(s["trace"]) for s in starts] == list(range(2, 17, 2))
    state = profile.restore_start(starts[-1])
    with pytest.raises(ValueError, match="history"):
        profile.restore_start({**starts[-1], "trace": []})
    ctx = prepare_legal_actions(state)
    obs = profile._build_five_channel_observation(state, ctx)
    assert obs[4].bool().tolist() == list(ctx.action_mask[:-1])
    for path in [synthetic_node(tmp_path, "native", board).path, synthetic_node(tmp_path, "scratch").path, _checkpoint(tmp_path)]:
        identity = profile.load_identity(path)
        model = profile.load_parent_model(identity, torch.device("cpu"))
        assert model.board == board
        assert model.blocks[0].message.neighbors[0].tolist() == [size**2-size, 1, size, size-1]
        saved = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        assert all(torch.equal(p, saved[key]) for key, p in model.named_parameters())
        policy, wdl = profile.infer_batch(model, obs.unsqueeze(0), torch.device("cpu"))
        assert policy.shape == (1, size**2+1) and wdl.shape == (1, 3)
    wrong = BoardSpec(13 if size != 13 else 19, 13 if size != 13 else 19, 1.5)
    with pytest.raises(ValueError):
        profile.load_identity(synthetic_node(tmp_path, "wrong", wrong).path)


@pytest.mark.parametrize("size", [9, 13, 16, 19])
def test_size_conditioned_arena_uses_evaluation_geometry(tmp_path, size):
    board = BoardSpec(size, size, 1.5)
    profile = get_profile(f"torus{size}|komi=1.5|5ch")
    for source in (TORUS9, board) if size != 9 else (TORUS9,):
        path = synthetic_node(tmp_path, source.name, source, architecture_id=SIZE_ARCHITECTURE_ID).path
        identity = profile.load_identity(path)
        model = profile.load_parent_model(identity, torch.device("cpu"))
        assert model.architecture_id == SIZE_ARCHITECTURE_ID and model.board == board
        assert model.size_features[0].item() == pytest.approx((size - 9) / 10)
        x = torch.zeros(2, *board.observation_shape)
        x[:, 2] = x[:, 4] = 1
        policy, wdl = profile.infer_batch(model, x, torch.device("cpu"))
        assert policy.shape == (2, board.action_count) and wdl.shape == (2, 3)
        assert torch.isfinite(policy).all() and torch.isfinite(wdl).all()
    wrong = BoardSpec(13 if size != 13 else 19, 13 if size != 13 else 19, 1.5)
    with pytest.raises(ValueError):
        profile.load_identity(synthetic_node(tmp_path, "wrong", wrong, architecture_id=SIZE_ARCHITECTURE_ID).path)


@pytest.mark.parametrize("size", [True, 16.0, "13", None, 17, 0])
def test_invalid_size(size):
    with pytest.raises(ValueError, match="board_size"):
        job.parse_job(match(size))


def test_rules_and_legacy_profile():
    for referee in ("daoqi", "mixed", "chinese", "japanese"):
        raw = match(16)
        raw["arenas"][0].update(referee=referee, komi=3.5)
        with pytest.raises(ValueError, match="golden"):
            job.parse_job(raw)
    assert get_profile("torus16").referee == "daoqi"
    assert get_profile("torus16|5ch").referee == "golden"
    with pytest.raises(ValueError):
        get_profile("torus19|5ch|referee=daoqi")
    with pytest.raises(ValueError):
        get_profile("torus13|komi=1.5")


def test_example_and_series_use_distinct_board_contracts(tmp_path):
    for line in ("a", "b"):
        register(tmp_path, name=line)
    raw = json.loads(Path("configs/operator/arena-torus-13-16-19-v1.json").read_text())
    for row in raw["arenas"]:
        row.update(candidate="a/M250", reference="b/M250")
    resolver = ArtifactResolver(tmp_path)
    steps = job.compile_job(raw, resolver=resolver)["workflow"]["steps"]
    requests = [_standalone_arena_request(step["config"], resolver) for step in steps]
    assert [r.evaluation_topology for r in requests] == ["torus13", "torus16", "torus19"]
    assert len({r.startset.fingerprint for r in requests}) == 3
    assert len({ArenaRunner._identity(r).fingerprint for r in requests}) == 3
    raw = {"schema": job.SCHEMA, "run_id": "series", "arenas": [
        {"id": "one", "reference": "a/M250", "candidate": "b/M250", "select_winner": True, "board_size": 16}]}
    step = job.compile_job(raw, resolver=resolver)["workflow"]["steps"][0]
    assert step["config"]["profile"].startswith("torus16|")


def test_periodic_and_final_boards_are_independent(tmp_path):
    raw = {"schema": job.SCHEMA, "run_id": "train", "parent": "a/M1",
           "arena": {"board_size": 19}, "final_arena": {"reference": "b/M1", "board_size": 13}}
    parsed = job.parse_job(raw)
    assert parsed["final_arena"]["board_size"] == 13
    assert job.parse_job({**raw, "final_arena": {"reference": "b/M1"}})["final_arena"]["board_size"] == 19
    node = synthetic_node(tmp_path, "a")
    arena = parsed["arena"]
    profile = job._arena_profile(arena)
    cfg = ContinuousTrainingConfig(parent_checkpoint=node.ref, lineage_id="train",
        effective_config=config(TORUS9), generations=1, arena_cadence=1, arena_profile=profile,
        arena_config=job._arena_execution(arena))
    assert cfg.arena_startset.id == "torus19-evaluation-starts-v2"
    assert get_profile(cfg.arena_profile).referee == "golden-2"
    with pytest.raises(ValueError, match="board_size"):
        job.parse_job({**raw, "self_play": {"rules": "mixed"}})


@pytest.mark.parametrize("size", [9, 13, 16, 19])
@pytest.mark.parametrize("training_komi,arena_komi", [(1.5, 3.5), (3.5, 2.5)])
def test_arena_rebinds_v4_komi(tmp_path, size, training_komi, arena_komi):
    path = synthetic_node(tmp_path, "source", BoardSpec(9, 9, training_komi),
                          architecture_id=KOMI_ARCHITECTURE_ID).path
    profile = get_profile(f"torus{size}|komi={arena_komi}|5ch|referee=golden-2")
    model = profile.load_parent_model(profile.load_identity(path), torch.device("cpu"))
    assert model.architecture_id == KOMI_ARCHITECTURE_ID
    assert model.board == BoardSpec(size, size, arena_komi)


@pytest.mark.parametrize("komi", [None, True, "3.5", float("nan"), float("inf"), 7.5])
def test_invalid_operator_komi(komi):
    raw = match(9)
    raw["arenas"][0].update(komi=komi, referee="golden-2")
    with pytest.raises(ValueError, match="komi"):
        job.parse_job(raw)
    raw["arenas"][0].update(komi=3.5, referee="golden")
    with pytest.raises(ValueError, match="GOLDEN"):
        job.parse_job(raw)
