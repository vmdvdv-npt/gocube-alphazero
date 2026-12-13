from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace

import pytest

from gocube_golden.provenance import file_sha256, sha256_fingerprint
from gocube_golden.rules import apply_action, legal_actions
from gocube_golden.scoring import score_terminal
from gocube_golden.state import PASS, initial_state
from gocube_golden.topology import TORUS_9X9
from gocube_golden.torus9_monolith import torus9_state_identity
from tools.arena_profiles import get_profile, daoqi_referee
from tools.arena_profiles.torus9 import _WorkerGame, _finish_game
from tools.daoqi.positions import TRIPLE_KO_CAPTURES, point, triple_ko_history
from gocube_history.analysis import rating_edges
from gocube_history.evaluations import arena_directory

ROOT = Path(__file__).resolve().parents[1]
KOMI = 1.5


def replay(trace):
    state = initial_state(topology=TORUS_9X9, komi=KOMI)
    for move in trace:
        state = apply_action(state, move).after
    return state


def witness(*, swapped=False):
    surround = [i for i in range(81) if i not in (0, 1, 40)]
    if swapped:
        return [1, *(a for i in surround for a in (i, PASS)), PASS]
    return [surround[0], 1, *(a for i in surround[1:] for a in (i, PASS)), PASS]


@pytest.fixture(scope="module")
def oracle():
    return daoqi_referee.prepare_oracle(KOMI)


@pytest.mark.katago_reference
@pytest.mark.parametrize("swapped,golden,daoqi", [(False, 76.5, 79.5), (True, -79.5, -82.5)])
def test_b9_witness_from_empty_board(oracle, swapped, golden, daoqi):
    path, _ = oracle
    trace = witness(swapped=swapped)
    final = replay(trace)
    assert score_terminal(final).margin_black == golden
    result = daoqi_referee.score_trace(path, final, trace)
    assert result.margin_black == daoqi
    assert daoqi_referee.score_board(path, final) == result
    assert daoqi_referee.DaoqiSearchAdapter(str(path)).terminal_result(final).margin_black == daoqi


@pytest.mark.katago_reference
def test_board_shortcut_matches_full_trace_and_reuses_process(oracle):
    import os
    path, _ = oracle
    connection = daoqi_referee._connection(os.getpid(), str(path))
    for seed in range(40):
        rng = random.Random(seed)
        state = replay([])
        trace = []
        for _ in range(10 + seed * 3):
            actions = tuple(a for a in legal_actions(state) if a != PASS)
            if not actions:
                break
            trace.append(rng.choice(actions))
            state = apply_action(state, trace[-1]).after
        trace.extend([PASS, PASS])
        final = replay(trace)
        assert daoqi_referee.score_board(path, final) == daoqi_referee.score_trace(path, final, trace, persistent=True)
        assert daoqi_referee._connection(os.getpid(), str(path)) is connection


@pytest.mark.katago_reference
def test_b9_daoqi_record_builds_the_same_wdl_score_and_ownership(oracle):
    from gocube_golden.torus9_adaptation import game_targets, target_fingerprint
    from gocube_golden.torus9_contract import TORUS9_CURRENT_PROFILE_ID, TORUS9_CURRENT_SELFPLAY_CONTRACT_ID
    from gocube_golden.torus9_monolith import Torus9SelfPlayGameRecord, Torus9SelfPlayPosition

    path, _ = oracle
    trace = witness()
    initial = state = replay([])
    positions = []
    for ply, move in enumerate(trace, 1):
        index = 81 if move == PASS else move
        visits = tuple(int(a == index) for a in range(82))
        positions.append(Torus9SelfPlayPosition(
            ply, torus9_state_identity(state), state.side_to_move.name, visits,
            tuple(map(float, visits)), move, ply, "test"))
        state = apply_action(state, move).after
    exact = daoqi_referee.score_game(path, state, trace)
    referee = daoqi_referee.referee_contract(KOMI)
    game = Torus9SelfPlayGameRecord(
        "test", "b9", TORUS9_CURRENT_PROFILE_ID, "profile", TORUS9_CURRENT_SELFPLAY_CONTRACT_ID,
        "search", "weights", "test", "checkpoint", "commit", "tree", True, 1, 1,
        torus9_state_identity(initial), tuple(positions), tuple(trace), exact.winner, None,
        referee=referee, formal_area=exact.ownership,
    )
    targets = game_targets(game)
    assert targets["contract"] == target_fingerprint(referee)
    assert targets["z"][:2].tolist() == [[1., 0., 0.], [0., 0., 1.]]
    assert targets["score"][:2].tolist() == pytest.approx([79.5 / 81.5, -79.5 / 81.5])
    assert targets["ownership"][:2].tolist() == [[0] * 81, [1] * 81]


def test_persistent_oracle_rejects_missing_executable_and_wrong_protocol(monkeypatch):
    state = replay([PASS, PASS])
    with pytest.raises(daoqi_referee.DaoqiRefereeError, match="unavailable"):
        daoqi_referee.score_board("/missing-daoqi-binary", state)
    monkeypatch.setattr(daoqi_referee, "_connection", lambda *a: SimpleNamespace(
        request=lambda data: {"ok": True, "katago_commit": daoqi_referee.SOURCE_COMMIT, "protocol": "old"}))
    with pytest.raises(daoqi_referee.DaoqiRefereeError, match="incompatible protocol"):
        daoqi_referee.score_board("/wrong-protocol", state)


def test_unresponsive_oracle_does_not_yield_a_terminal_value(tmp_path, monkeypatch):
    import sys

    script = tmp_path / "unresponsive-oracle"
    script.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    script.chmod(0o700)
    monkeypatch.setattr(daoqi_referee, "REQUEST_TIMEOUT_SECONDS", 0.03)
    with pytest.raises(daoqi_referee.DaoqiRefereeError, match="unavailable"):
        daoqi_referee.DaoqiSearchAdapter(str(script)).terminal_utility(replay([PASS, PASS]))


@pytest.mark.katago_reference
def test_oracle_rejects_history_with_illegal_superko(oracle):
    path, _ = oracle
    full_trace = triple_ko_history() + TRIPLE_KO_CAPTURES + ("pass", "pass")
    request = {"op": "score_trace", "komi": KOMI,
               "actions": [PASS if move == "pass" else point(move) for move in full_trace]}
    result = subprocess.run([str(path)], input=json.dumps(request) + "\n",
                            capture_output=True, text=True, check=True)
    reply = json.loads(result.stdout)
    assert not reply["ok"]
    assert reply["error"] == f"Illegal trace move at ply {len(full_trace)-2}"


def test_default_and_bad_referee_selection():
    assert get_profile("torus9").referee == "golden"
    with pytest.raises(ValueError, match="Malformed Torus9 profile"):
        get_profile("torus9|referee=unknown")
    with pytest.raises(ValueError, match="Unsupported komi"):
        get_profile("torus9|komi=1.25|referee=daoqi")


def test_frozen_start_must_match_legal_history():
    start = replay(witness()[:-2])
    daoqi_referee.validate_start_history(start, witness()[:-2])
    with pytest.raises(ValueError, match="complete legal history"):
        daoqi_referee.validate_start_history(start, [])


def test_incompatible_oracle_never_yields_a_score(monkeypatch):
    # Sufficient to reach the protocol check, with an intentionally wrong identity.
    trace = [PASS, PASS]
    board = replay(trace)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout=json.dumps({"ok": True, "katago_commit": "different"})))
    with pytest.raises(daoqi_referee.DaoqiRefereeError, match="incompatible katago_commit"):
        daoqi_referee.score_trace(Path("/incompatible"), board, trace)


def test_oracle_failure_and_watchdog_have_no_arena_score():
    task = dict.fromkeys(("run_id", "comparison", "pair_id", "game_id", "start_id", "state",
                          "candidate_hash", "reference_hash"), "fixture")
    task.update(worker_id=0, candidate_black=True, trace=[], referee={"id": "daoqi"},
                daoqi_oracle="/unavailable-test-oracle")
    actions = [dict(action=PASS), dict(action=PASS)]
    failure = _finish_game(_WorkerGame(task, replay([PASS, PASS]), actions, 2, 0), referee="daoqi")
    assert failure["technical_termination"] == "ERROR_REFEREE"
    capped = _finish_game(_WorkerGame(task, replay([PASS]), actions[:1], 1, 0,
                                    technical="TRUNCATED_MOVE_LIMIT"), referee="daoqi")
    assert capped["technical_termination"] == "TRUNCATED_MOVE_LIMIT"
    for row in (failure, capped):
        assert row["formal_result"] is row["mapped_result"] is row["margin_black"] is None


def test_daoqi_excluded_from_historical_elo(tmp_path):
    summary = {"games": 2, "W/L/D": [1, 1, 0], "technical_games": 0,
               "arena_profile": "torus9|komi=1.5|referee=daoqi",
               "scientific_contract": {"komi": 1.5, "simulations": 64, "rules_fingerprint": "same-rules"}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    row = arena_directory(tmp_path, None, {})
    assert row["valid"] and row["historical_golden_elo"] is False
    # Supply valid endpoints as a separate concern. The same observations
    # without the Daoqi tag may enter the historical Golden pool.
    row["issues"] = []
    golden = {k: v for k, v in row.items() if k != "historical_golden_elo"}
    golden["id"] = "golden"
    assert list(rating_edges({"arenas": {"dao": row, "golden": golden}}).values()) == [[golden]]


@pytest.mark.katago_reference
def test_supervised_arena_cpu_uses_selected_referee(tmp_path, monkeypatch):
    import torch

    from gocube_golden.neural import model_hash
    from gocube_golden.orchestrator_v2 import ArenaRunRequest, ArenaRunner, ResolvedCheckpointNode
    from gocube_golden.orchestrator_v2.contracts import ArtifactRef, CheckpointNode, CheckpointRef, EffectiveConfigRef, StartsetRef
    from gocube_golden.orchestrator_v2.execution_permit import _test_authority
    from gocube_golden.torus9_m137_5ch import Torus9M137FiveChannelGraphNet
    from tools.arena_engine import ArenaExecutionConfig

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("AZ_ORCHESTRATOR_RUNTIME_ROOT", str(tmp_path / "execution"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    model = Torus9M137FiveChannelGraphNet()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.pass_policy.bias.fill_(20)
    lineage = tmp_path / "fixture"
    checkpoint = lineage / "checkpoints" / "M0.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    checkpoint.with_suffix(".metadata.json").write_text(json.dumps({
        "architecture_id": model.architecture_id,
        "architecture_config": model.architecture_config,
        "observation_shape": [5, 81], "model_hash": model_hash(model),
    }))
    ref = CheckpointRef("torus9", "fixture", "M0", 0, "checkpoints/M0.pt", file_sha256(checkpoint))
    fake = ArtifactRef("metadata/fixture.json", "sha256:" + "a"*64)
    node = CheckpointNode(checkpoint=ref, genesis=True, parent=None, fresh_replay=None,
                          effective_config=EffectiveConfigRef(fake, fake.sha256), provenance=fake)
    resolved = ResolvedCheckpointNode(node=node, checkpoint=SimpleNamespace(path=checkpoint),
                                      effective_config=SimpleNamespace(), provenance=SimpleNamespace(),
                                      owner_root=lineage, owner_status="ACTIVE")
    trace = witness()[:-2]
    startset_path = tmp_path / "start.json"
    body = {"schema": "torus9-frozen-startset-v1", "master_seed": 13, "pairs": [{
        "start_id": "b9", "pair_id": "b9", "state": torus9_state_identity(replay(trace)), "trace": trace,
    }]}
    fingerprint = sha256_fingerprint(body)
    startset_path.write_text(json.dumps({**body, "fingerprint": fingerprint}))
    startset = StartsetRef("b9", ArtifactRef("start.json", file_sha256(startset_path)), fingerprint)
    runner = ArenaRunner(runs_root=tmp_path / "runs")
    outcomes = []
    profiles = [("5ch|referee=golden-2", 79.5, 2), ("5ch|referee=daoqi", 79.5, 2), ("referee=japanese", 2.5, 6)]
    with _test_authority(code_identity=commit):
        for suffix, margin, passes in profiles:
            request = ArenaRunRequest(
                candidate=resolved, reference=resolved, master_seed=13, startset=startset,
                config=ArenaExecutionConfig(games=2, workers=1, games_per_worker=1, inference_batch_rows=1,
                                            device="cpu", strict_production=False, early_gate_enabled=False),
                profile=f"torus9|komi=1.5|simulations=1|{suffix}", execution_code_commit=commit,
                workload={"startset_path": str(startset_path), "startset_fingerprint": fingerprint},
            )
            result = runner.run(request)
            outcomes.append(result)
            assert result.validity == "VALID"
            assert result.wld == (1, 1, 0)
            records = [json.loads(line) for line in (result.output_dir / "games.jsonl").read_text().splitlines()]
            assert len(records) == 2
            for row in records:
                assert [step["action"] for step in row["action_trace"]] == [PASS] * passes
                assert row["margin_black"] == margin
                assert row["referee"] == result.summary["referee"]
    golden2, daoqi, japanese = outcomes
    assert golden2.summary["referee"]["id"] == "golden-2"
    assert japanese.summary["by_rules"]["japanese"]["W/L/D"] == [1, 1, 0]
    assert japanese.evaluation_id != daoqi.evaluation_id
    assert golden2.evaluation_id != daoqi.evaluation_id
    manifest = json.loads((daoqi.output_dir / "manifest.json").read_text())
    assert manifest["referee"] == daoqi.summary["referee"]
    assert manifest["referee"]["name"] == "Дао-ци (Daoqi)"
    assert manifest["referee"]["source_commit"] == daoqi_referee.SOURCE_COMMIT
    assert daoqi.identity.scientific_contract["referee"]["version"] == daoqi_referee.PROTOCOL
    assert manifest["historical_golden_elo"] is False
