"""Only synthetic histories and a tiny synthetic scratch learner."""
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch

from gocube_golden.artifact_graph import CheckpointRef, EffectiveConfig
from gocube_golden.board_spec import TORUS9_RULES as BOARD
from gocube_golden.model_factory import extend_rule_inputs, model_metadata, new_model
from gocube_golden.orchestrator_v2 import operator_job
from gocube_golden.orchestrator_v2.execution_permit import _test_authority
from gocube_golden.provenance import file_sha256
from gocube_golden.state import PASS
from gocube_golden.torus9_adaptation import validate_game
from gocube_golden.torus9_five_channel_training import OrdinaryTrainer, SCHEMA, load_replay
from gocube_golden.torus9_m137_5ch import RULES_ARCHITECTURE_ID, build_five_channel_observation
from gocube_golden.torus9_rules import RuleSearchAdapter, arena_profile, contract, prepare, read_state
from tools.arena_profiles import get_profile
from tools.arena_profiles.daoqi_referee import DaoqiRefereeError
from tools.daoqi.positions import TRIPLE_KO_CAPTURES, point, triple_ko_history
from test_five_channel_boards import scratch_parent


@pytest.fixture(scope="module")
def oracle():
    return prepare("mixed")


def test_compatible_zero_extension_and_optimizer_resume(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path / "S1.pt"
    scratch_parent(path)
    original = file_sha256(path)
    learner = OrdinaryTrainer(path, seed=7, learning_rate=.0001)
    source = learner.model
    old = learner.optimizer.state[source.input_projection.weight]
    learner.enable_rule_inputs()
    x = torch.randn(2, 12, 81)
    for a, b in zip(source.forward_auxiliary(x[:, :5]), learner.model.forward_auxiliary(x)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    new = learner.optimizer.state[learner.model.input_projection.weight]
    for name in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(new[name][:, :5], old[name])
        assert not new[name][:, 5:].any()
    assert new["step"] == old["step"] == 1
    assert file_sha256(path) == original
    assert learner.model.board == BOARD
    with pytest.raises(ValueError, match="referee"):
        model_metadata(learner.model)
    with pytest.raises(ValueError, match="referee"):
        model_metadata(learner.model, referee={**contract("mixed"), "source_commit": "other"})


def test_operator_round_trip_and_model_contract():
    payload = json.loads(Path("configs/operator/torus9-s118-mixed-rules-v1.json").read_text())
    job = operator_job.parse_job(payload)
    assert job == operator_job.parse_job(job)
    with pytest.raises(ValueError, match="rules"):
        operator_job.parse_job(dict(payload, self_play={"rules": "guess"}))
    with pytest.raises(ValueError, match="validation"):
        operator_job.parse_job(dict(payload, training={"games_per_iteration": 2}))
    for length_index in range(8):
        assert {arena_profile("mixed", i) for i in (length_index, length_index + 8)} == {"chinese", "japanese"}
    for mode in ("chinese", "japanese", "mixed"):
        profile = get_profile(operator_job._arena_profile(job["arena"], rules=mode))
        assert profile.observation_shape == BOARD.observation_shape
        assert profile.referee == mode
        model = extend_rule_inputs(new_model(hidden=8, blocks=1))
        assert profile.matches_metadata(model_metadata(model, referee=contract(mode)))
        assert not get_profile("torus9|5ch").matches_metadata(model_metadata(model, referee=contract(mode)))


@pytest.mark.katago_reference
def test_wasted_invasion_pass_and_second_encore_compensation(oracle):
    # Black owns two single eyes and one two-point eye. White can throw in at 1.
    base = [a for i in range(81) if i not in (0, 1, 40, 60) for a in (i, PASS)][:-1]
    for name, passes in (("chinese", 2), ("japanese", 6)):
        settled = read_state(oracle, name, base + [PASS] * passes)
        invasion = read_state(oracle, name, base + [1] + [PASS] * passes)
        assert settled.score.ownership == invasion.score.ownership == (1,) * 81
        assert settled.score.margin_black == (79.5 if passes == 2 else 2.5)
        assert invasion.score.margin_black == (79.5 if passes == 2 else 3.5)
        if name == "japanese":
            # Choosing to capture in the final encore must not cost a territory point.
            cleanup = read_state(oracle, name, base + [1] + [PASS] * 4 + [0, PASS, PASS])
            assert cleanup.score == invasion.score
            assert cleanup.white_bonus == 76
            assert cleanup.second_start[1] == 2 and cleanup.stones[1] == 0
            assert read_state(oracle, name, base + [1, 0] + [PASS] * 6).score == settled.score
            adapter = RuleSearchAdapter(oracle)
            assert adapter.terminal_utility(settled) > -adapter.terminal_utility(invasion)
    with pytest.raises(DaoqiRefereeError):
        read_state(oracle, "chinese", base + [PASS] * 3)


@pytest.mark.katago_reference
def test_seki_dame_and_prisoners(oracle):
    # Two bands wrapping vertically. Each has an eye, both share two liberties.
    holes = {3, 53, 37, 42}
    def band(black):
        return [i for i in range(81) if (i % 9 < 4) == black and i not in holes]
    trace = [a for pair in zip_longest(band(True), band(False), fillvalue=PASS) for a in pair]
    territory = read_state(oracle, "japanese", trace + [PASS] * 6)
    area = read_state(oracle, "chinese", trace + [PASS] * 2)
    assert territory.score.margin_black == -1.5
    assert all(territory.score.ownership[i] == 0 for i in holes)
    assert area.score.ownership[37] == 1 and area.score.ownership[42] == 2
    assert area.score.ownership[3] == area.score.ownership[53] == 0


@pytest.mark.katago_reference
def test_triple_ko_and_encore_lift_across_seam(oracle):
    start = [PASS if m == "pass" else point(m) for m in triple_ko_history()]
    captures = list(map(point, TRIPLE_KO_CAPTURES))
    with pytest.raises(DaoqiRefereeError, match="Illegal"):
        read_state(oracle, "chinese", start + captures)
    cyclic = read_state(oracle, "japanese", start + captures * 2)
    assert cyclic.no_result and cyclic.score is None
    assert RuleSearchAdapter(oracle).terminal_utility(cyclic) == 0
    ko = read_state(oracle, "japanese", start + [PASS, PASS, 0])
    assert ko.phase == 1 and ko.blocked == (0,)
    x = build_five_channel_observation(ko, BOARD)
    assert x[4, 0] == x[9, 0] == x[1, 0] == 1
    for lift in (0, 8):
        after = RuleSearchAdapter(oracle).apply_action(ko, lift)
        assert not after.blocked and after.stones == ko.stones and after.white_bonus == ko.white_bonus


@pytest.mark.katago_reference
def test_mixed_generation_from_scratch_and_replay(tmp_path, oracle):
    from gocube_golden.artifact_resolver import ArtifactResolver
    from gocube_golden.orchestrator_v2.generation_runner import GenerationRunner, OutputLineage, ResolvedGenerationInput
    from gocube_golden.orchestrator_v2.production_lineage import ProductionLineage
    from gocube_golden.orchestrator_v2.topology_binding import production_path_for

    torch.set_num_threads(1)
    path = tmp_path / "S1.pt"
    scratch_parent(path)
    ref = CheckpointRef("torus9", "source", path.stem, 0, path.name, file_sha256(path))
    source = SimpleNamespace(ref=ref, path=path, generation=0)
    referee = contract("mixed")
    fingerprint = BOARD.target_fingerprint(referee)
    cfg = EffectiveConfig(
        topology="torus9", compatibility={"input_channels": 12, "board_spec": asdict(BOARD),
            "architecture_id": RULES_ARCHITECTURE_ID, "target_fingerprint": fingerprint},
        self_play={"komi": 1.5, "games_per_iteration": 4, "mcts_simulations": 1, "tree_reuse": True,
                   "rules": "mixed", "referee": referee}, arena={"referee": referee},
        training={"batch_size": 2, "optimizer": "Adam", "weight_decay": 0., "l2_sp": False,
                  "learning_rate": .0001, "optimizer_steps_per_iteration": 1},
        replay={"cap": None, "generations": 2},
        execution={"device": "cpu", "workers": 1, "training_master_seed": 7, "selfplay_master_seed": 99},
        extensions={"training_driver": SCHEMA})
    root, resolved = ProductionLineage(tmp_path).prepare(
        topology="torus9", lineage_id="online", parent=source, effective_config=cfg,
        experiment_id="test", arm_id="test")
    output = OutputLineage("torus9", root.name, root)
    for generation in (1, 2):
        with _test_authority(topology="torus9"):
            result = GenerationRunner(production_path_for("torus9")).run(
                ResolvedGenerationInput(source, generation, resolved, output))
        source = ArtifactResolver(tmp_path).checkpoint(result.checkpoint)
        raw = torch.load(source.path, weights_only=True)
        summary = json.loads((root / f"iter-{generation:02d}-summary.json").read_text())
        for key, stats in summary["rules"].items():
            assert stats["fresh"]["games"] == 2
            assert stats["fresh"]["first_encore_moves"] == (4 if key == "japanese" else 0)
            assert stats["fresh"]["second_encore_moves"] == (4 if key == "japanese" else 0)
            assert stats["fresh"]["moves_after_first_double_pass"] == (8 if key == "japanese" else 0)
            assert {"wdl", "policy", "score_mae_points"} <= stats["validation"].keys()
            assert stats["baseline_validation"].keys() == stats["validation"].keys()
        assert raw["ordinary_update"] == generation
        assert set(raw["clock_origin"].values()) == {1}
        assert raw["metadata"]["referee"] == referee
        train = load_replay(raw["replay_buckets"], split="train", board=BOARD, contract=fingerprint)
        heldout = load_replay(raw["validation_buckets"], split="validation", board=BOARD, contract=fingerprint)
        assert {g["profile"] for g in train} == {g["profile"] for g in heldout} == {"chinese", "japanese"}
        assert not {g["game_id"] for g in train} & {g["game_id"] for g in heldout}
        for game in train:
            japan = game["profile"] == "japanese"
            assert game["observation"].shape == (6 if japan else 2, 12, 81)
            assert game["observation"][:, 5, 0].tolist() == ([1] * 6 if japan else [0, 0])
            if japan:
                assert game["observation"][:, 7, 0].tolist() == [0, 0, 0, 0, 1, 1]
            with pytest.raises(ValueError):
                validate_game(dict(game, white_bonus=1), board=BOARD, contract=fingerprint)
            with pytest.raises(ValueError):
                validate_game(dict(game, profile="bad"), board=BOARD, contract=fingerprint)


@pytest.mark.katago_reference
def test_cross_architecture_arena_pairing_and_search_values(tmp_path, oracle):
    from tools.arena_profiles.torus9 import _WorkerGame, _finish_game
    from gocube_golden.torus9_adaptation import save_torch

    referee = contract("mixed")
    profile = get_profile("torus9|komi=1.5|referee=mixed")
    path = tmp_path / "S1.pt"
    scratch_parent(path)
    learner = OrdinaryTrainer(path, seed=7, learning_rate=.0001)
    parent = learner.model
    original = model_metadata(parent)
    # The registered parent has both payload and sidecar metadata.
    save_torch(path, {"metadata": original, "model_state_dict": parent.state_dict()})
    path.with_suffix(".metadata.json").write_text(json.dumps({**original, "artifact_sha256": file_sha256(path)}))
    learner.enable_rule_inputs()
    child = tmp_path / "M1.pt"
    learner.save(child, config_hash="fixture", parent={}, replay_buckets=[], referee=referee)
    candidate, reference = map(profile.load_identity, (child, path))
    tasks, _ = profile.build_tasks(run_id="test", comparison="test", candidate=candidate, reference=reference,
                                   master_seed=14, games=4, workers=1)
    assert [t["rules_profile"] for t in tasks] == ["chinese", "chinese", "japanese", "japanese"]
    records = []
    for task in tasks:
        key = task["rules_profile"]
        actions = [PASS] * (6 if key == "japanese" else 2)
        state = read_state(oracle, key, task["trace"] + actions)
        game = _WorkerGame(task, state, [{"action": a} for a in actions], len(actions), 0)
        records.append(_finish_game(game, referee="mixed"))
    summary = profile.summarize(records, candidate_label="M1", reference_label="S1", pairs=2)
    assert set(summary["by_rules"]) == {"japanese", "chinese"}
    assert not summary["historical_golden_elo"]
    from gocube_golden.provenance import sha256_fingerprint
    from tools.arena_engine import ArenaExecutionConfig
    assert summary["arena_contract_fingerprint"] == sha256_fingerprint(
        profile.scientific_contract(ArenaExecutionConfig(games=4)))
    assert len({v["arena_contract_fingerprint"] for v in summary["by_rules"].values()}) == 2
    x = torch.stack([build_five_channel_observation(read_state(oracle, r), BOARD) for r in ("chinese", "japanese")])
    for identity in (candidate, reference):
        model = profile.load_parent_model(identity, torch.device("cpu"))
        policy, values = profile.infer_batch(model, x, torch.device("cpu"))
        assert policy.shape == (2, 82)
        _, wdl, _, score = model.forward_auxiliary(x[:, :model.board.input_channels])
        expected = wdl.softmax(1)
        utility = (expected[:, 0] - expected[:, 2] + 0.1 * (2 / torch.pi) * torch.atan(score * 81.5 / 18)) / 1.1
        torch.testing.assert_close(values[:, 0] - values[:, 2], utility)


@pytest.mark.katago_reference
def test_same_ownership_opposite_winners_replay_and_tamper(oracle):
    from dataclasses import replace
    from gocube_golden.torus9_adaptation import game_targets
    from gocube_golden.torus9_monolith import (
        Torus9SelfPlayGameRecord, Torus9SelfPlayPosition, profile_id_for, search_id_for,
    )

    def band(black):
        return [i for i in range(81) if (i % 9 < 5) == black and i not in (19, 37, 6, 24, 42)]

    # No captures. Black has 43 stones + 2 eyes. White has 33 stones + 3 eyes.
    base = [a for pair in zip_longest(band(True), band(False), fillvalue=PASS) for a in pair][:-1]
    referee = contract("mixed")
    targets = []
    for game_id, profile, passes, expected in (("g-0", "chinese", 2, 7.5), ("g-1", "japanese", 6, -2.5)):
        actions = tuple(base + [PASS] * passes)
        final = read_state(oracle, profile, actions)
        assert final.score.margin_black == expected
        positions = []
        for i, action in enumerate(actions):
            votes = tuple(int(j == (81 if action == PASS else action)) for j in range(82))
            state = {"profile": profile, "komi": 1.5, "trace": list(actions[:i])}
            positions.append(Torus9SelfPlayPosition(i+1, state, "WHITE" if i % 2 else "BLACK",
                votes, tuple(map(float, votes)), action, 1, "test"))
        record = Torus9SelfPlayGameRecord(
            "test", game_id, profile_id_for(BOARD), BOARD.target_fingerprint(), search_id_for(BOARD),
            "search", "weights", "test", "checkpoint", "commit", "tree", True, 1, 1,
            positions[0].state, tuple(positions), actions, final.score.winner, None,
            referee=referee, formal_area=final.score.ownership)
        game = game_targets(record, board=BOARD)
        validate_game(game, board=BOARD, contract=BOARD.target_fingerprint(referee))
        assert game["score"][:2].tolist() == pytest.approx([expected / 81.5, -expected / 81.5])
        with pytest.raises(ValueError, match="terminal score"):
            game_targets(replace(record, formal_area=(0,) * 81), board=BOARD)
        with pytest.raises(ValueError, match="history disagree"):
            game_targets(replace(record, positions=tuple(reversed(positions))), board=BOARD)
        targets.append(game)
    assert torch.equal(targets[0]["ownership"][0], targets[1]["ownership"][0])
    assert targets[0]["z"][0].tolist() == [1, 0, 0]
    assert targets[1]["z"][0].tolist() == [0, 0, 1]


@pytest.mark.katago_reference
@pytest.mark.parametrize("seed", range(8))
def test_japanese_against_separate_graph_v3_implementation(oracle, seed):
    import random
    from alphazero.envs.gocube import katago_v3 as v3
    from alphazero.envs.gocube.core import torus_topology

    rng = random.Random(seed)
    topology = torus_topology(9)
    reference = v3.initial_v3_state(topology)
    current = read_state(oracle, "japanese")
    for ply in range(200):
        assert current == read_state(oracle, "japanese", current.trace)
        assert current.stones == tuple(reference.board)
        assert current.white_bonus == reference.white_bonus_score
        assert current.is_terminal == bool(reference.terminal_kind)
        assert current.legal == tuple(v3.v3_valid_moves(reference, topology))
        if current.is_terminal:
            terminal = v3.terminal_from_state(reference, topology, BOARD.komi)
            assert current.no_result == terminal.no_result
            if not current.no_result:
                assert current.score.margin_black == terminal.score.black - terminal.score.white
                assert current.score.winner == terminal.score.winner.upper()
                assert current.score.ownership == tuple((i + 1) % 3 for i in terminal.ownership.argmax(1))
            return
        points = current.context().actions[:-1]
        passing = not points or ply >= 155 or rng.random() < (0.025 if ply < 65 else 0.22)
        action = PASS if passing else rng.choice(points)
        reference = v3.apply_v3_action(reference, 81 if passing else action, topology)
        current = RuleSearchAdapter(oracle).apply_action(current, action)
    pytest.fail("Forced passes did not resolve the Japanese game")


@pytest.mark.katago_reference
def test_rule_serving_catalog_moves_games_and_replay(tmp_path, oracle):
    from alphazero.envs.gocube.integration.service import GoCubeAlphaZeroService
    from alphazero.envs.gocube.integration.errors import CheckpointIncompatible, TerminalPosition
    from alphazero.envs.gocube.integration.golden_generation import replay_protocol_game

    path = tmp_path / "S1.pt"
    scratch_parent(path)
    learner = OrdinaryTrainer(path, learning_rate=.0001, seed=7)
    learner.enable_rule_inputs()
    root = tmp_path / "online"
    for i, mode in enumerate(("mixed", "japanese", "chinese"), 1):
        learner.save(root / f"checkpoints/M{i}.pt", config_hash="fixture",
                     parent={}, replay_buckets=[], referee=contract(mode))
    (root / "manifest.json").write_text(json.dumps({"lineage_id": "online", "status": "ACTIVE"}))
    manifest = tmp_path / "publication.json"
    manifest.write_text(json.dumps({"schema": "gocube-production-checkpoint-publication-v1",
        "entries": [{"topology": "torus9", "lineage_id": "online", "checkpoint_ranges": [[1, 3]]}]}))
    service = GoCubeAlphaZeroService(str(root), device="cpu", publication_manifest=str(manifest))
    assert service.catalog.get("online@1").to_api()["supportedRuleSets"] == ["chinese", "japanese"]
    settings = dict(topology="torus", size=9, komi=1.5, mcts_sims=2)
    for mode, count in (("chinese", 2), ("japanese", 6)):
        request = dict(protocolVersion=1, blackCheckpointId="online@1",
                       whiteCheckpointId="online@1", ruleSet=mode, mctsSims=2)
        game = service.generate_game(request)["game"]
        assert game["ruleSet"] == mode and len(game["moves"]) == count
        assert replay_protocol_game(game).score.margin_black == -1.5
        move = service.select_move(checkpoint_id="online@1", rule_set=mode,
                                   history=game["moves"][:-1], **settings)
        assert move["action"] == game["moves"][-1]["action"]
        with pytest.raises(TerminalPosition):
            service.select_move(checkpoint_id="online@1", rule_set=mode, history=game["moves"], **settings)
        with pytest.raises(CheckpointIncompatible):
            service.select_move(checkpoint_id="online@2" if mode == "chinese" else "online@3",
                                rule_set=mode, history=[], **settings)


def test_balanced_positions_odd_batch_and_resume(tmp_path):
    from gocube_golden.torus9_five_channel_training import OrdinaryReplayWindow
    path = tmp_path / "S1.pt"
    scratch_parent(path)
    learner = OrdinaryTrainer(path, learning_rate=.0001, seed=7, batch_size=9)
    learner.enable_rule_inputs()
    def samples(key, length, value):
        return {"profile": key, **{field: torch.full((length,), value)
                for field in ("score", "pi", "z", "observation", "ownership")}}
    replay = OrdinaryReplayWindow.from_games([samples("chinese", 2, 0.), samples("japanese", 120, 1.)])
    first = learner.batch(replay, 1)["score"]
    second = learner.batch(replay, 2)["score"]
    assert first.sum() == 5 and second.sum() == 4
    assert torch.equal(first, learner.batch(replay, 1)["score"])


@pytest.mark.katago_reference
def test_cached_search_branching_and_control(oracle):
    from gocube_golden.orchestrator_v2.production_entrypoint import _torus_profile_with_search
    from tools.arena_engine import ArenaExecutionConfig
    from gocube_golden.provenance import sha256_fingerprint
    prefix = list(range(8))
    for mode in ("chinese", "japanese", "chinese"):
        for suffix in ([22], [26], [PASS, PASS]):
            trace = prefix + suffix
            assert read_state(oracle, mode, trace, search=True) == read_state(oracle, mode, trace)
        with pytest.raises(DaoqiRefereeError):
            read_state(oracle, mode, prefix + [0], search=True)
        with pytest.raises(DaoqiRefereeError):
            read_state(oracle, mode, [0.] + prefix[1:], search=True)
    terminal = read_state(oracle, "japanese", [PASS] * 6)
    assert RuleSearchAdapter(oracle, wdl_only=True).terminal_utility(terminal) == -1.
    assert -1 < RuleSearchAdapter(oracle).terminal_utility(terminal) < 0
    profile = "torus9|komi=1.5|referee=mixed"
    control = get_profile(_torus_profile_with_search(profile + "|utility=wdl", {"simulations": 2}))
    assert control.wdl_only
    assert control.scientific_contract(ArenaExecutionConfig(games=64))["referee"]["utility"]["static_atan_weight"] == 0
    config = ArenaExecutionConfig(games=64)
    assert sha256_fingerprint(control.scientific_contract(config)) != sha256_fingerprint(
        get_profile(control.profile_id.removesuffix("|utility=wdl")).scientific_contract(config))
    model = extend_rule_inputs(new_model(hidden=8, blocks=1)).eval()
    x = build_five_channel_observation(read_state(oracle, "chinese"), BOARD).unsqueeze(0)
    _, wdl = control.infer_batch(model, x, torch.device("cpu"))
    torch.testing.assert_close(wdl, model.forward_auxiliary(x)[1].softmax(1))
