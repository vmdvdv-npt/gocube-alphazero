"""One optimizer and native-sized batches across synthetic torus games."""
from collections import Counter
from dataclasses import asdict
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gocube_golden import gns
from gocube_golden.gns_build import library
from gocube_golden.artifact_graph import CheckpointRef, EffectiveConfig
from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.board_spec import TORUS9
from gocube_golden.orchestrator_v2 import operator_job
from gocube_golden.orchestrator_v2.board_mix import BOARDS, BoardMix
from gocube_golden.orchestrator_v2.execution_permit import _test_authority
from gocube_golden.orchestrator_v2.generation_runner import GenerationRunner, OutputLineage, ResolvedGenerationInput
from gocube_golden.orchestrator_v2.production_lineage import ProductionLineage
from gocube_golden.orchestrator_v2.topology_binding import production_path_for
from gocube_golden.provenance import file_sha256
from gocube_golden.torus9_five_channel_training import SCHEMA, OrdinaryTrainer, load_replay
from gocube_golden.torus9_m137_5ch import SCRATCH_ARCHITECTURE_ID, SIZE_ARCHITECTURE_ID, KOMI_ARCHITECTURE_ID, MLV_ARCHITECTURE_ID
from test_five_channel_boards import scratch_parent


def example():
    return json.loads((Path(__file__).parents[1] / "configs/operator/torus9-s118-board-mix-v1.json").read_text())


def test_plan_roundtrip_and_shard_boundaries():
    job = operator_job.parse_job(example())
    assert operator_job.parse_job(job) == job
    weights = job["self_play"]["board_mix"]
    mix = BoardMix.parse(weights, 160, 160)
    assert mix.games == mix.updates == {"19": 128, "13": 16, "9": 16}
    assert Counter(mix.schedule()) == mix.updates
    two = BoardMix.parse({"13": 1, "19": 3}, 201, 11)
    assert two.games == {"13": 50, "19": 151}
    assert list(two.shards()) == [(0, 50, BOARDS["13"], True), (50, 128, BOARDS["19"], True),
                                  (178, 23, BOARDS["19"], False)]
    assert Counter(two.schedule()) == {"13": 3, "19": 8}


@pytest.mark.parametrize("weights", [None, {}, {"16": 0}, {"9": 1, "17": 1}, {"19": True, "13": 1},
                                     {"19": 1, "13": 0}, {"19": 1, "13": .1}, {"19": 1000, "9": 1}])
def test_invalid_weights(weights):
    with pytest.raises(ValueError, match="board_mix"):
        operator_job.parse_job({**example(), "self_play": {"board_mix": weights}})


def test_disallow_ambiguous_modes():
    job = example()
    job["self_play"]["rules"] = "mixed"
    with pytest.raises(ValueError, match="board_mix"):
        operator_job.parse_job(job)
    with pytest.raises(ValueError, match="one update"):
        BoardMix.parse({"19": 2, "13": 1}, 12, 1)


def test_shared_parameters_and_gradients(tmp_path):
    path = tmp_path / "S1.pt"
    scratch_parent(path)
    learner = OrdinaryTrainer(path, seed=7, learning_rate=.0001, batch_size=2)
    for board in BOARDS.values():
        model = learner.board_model(board)
        source = dict(learner.model.named_parameters())
        assert all(p is source[k] for k, p in model.named_parameters())
        assert model.blocks[0].message.neighbors[0, -1] == board.width - 1
        learner.optimizer.zero_grad(set_to_none=True)
        value = model.forward_auxiliary(torch.ones(2, *board.observation_shape))[1]
        value[:, 0].sum().backward()
        assert learner.model.input_projection.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("architecture,golden2", [
    (arch, local) for arch in (SCRATCH_ARCHITECTURE_ID, SIZE_ARCHITECTURE_ID) for local in (False, True)
] + [(KOMI_ARCHITECTURE_ID, True), (MLV_ARCHITECTURE_ID, True)])
def test_mixed_generation_and_reload(tmp_path, architecture, golden2):
    weights = {"19": 2, "13": 1, "9": 1}
    if architecture == MLV_ARCHITECTURE_ID:
        weights = {"9": 1, "13": 1, "16": 1, "19": 1}
    _generation_and_reload(tmp_path, architecture, golden2, weights)


@pytest.mark.parametrize("backend", [
    gns.PYTHON, pytest.param(gns.BACKEND, marks=pytest.mark.skipif(not library().exists(), reason="build GNS first"))
])
def test_v5_torus16_only(tmp_path, backend):
    _generation_and_reload(tmp_path, MLV_ARCHITECTURE_ID, True, {"16": 1}, arena_size=16, backend=backend)


def test_multi_komi_generation(tmp_path):
    _generation_and_reload(tmp_path, MLV_ARCHITECTURE_ID, True, {"9": 1}, komis={"1.5": 1, "4.5": 1})


def test_komi_adaptation_generation(tmp_path):
    _generation_and_reload(tmp_path, MLV_ARCHITECTURE_ID, True, {"9": 1},
                           komis={"1.5": 1, "4.5": 1}, budgets={"2": 1, "3": 1})


def _generation_and_reload(tmp_path, architecture, golden2, weights, arena_size=9, backend=None, komis=None, budgets=None):
    from gocube_golden.golden2 import referee_contract
    komi = {KOMI_ARCHITECTURE_ID: 3.5, MLV_ARCHITECTURE_ID: 6.5}.get(architecture, 1.5)
    referee = referee_contract(komi)
    torch.set_num_threads(1)
    path = tmp_path / "S1.pt"
    scratch_parent(path, architecture)
    ref = CheckpointRef("torus9", "source", path.stem, 0, path.name, file_sha256(path))
    parent = SimpleNamespace(ref=ref, path=path, generation=0)
    mix = BoardMix.parse(weights, 8, 4, referee=referee, komi_mix=komis)
    base = EffectiveConfig(
        topology="torus9", compatibility={"input_channels": 5, "board_spec": asdict(TORUS9),
            "architecture_id": architecture, "target_fingerprint": TORUS9.target_fingerprint()},
        self_play={"komi": 1.5}, training={"optimizer": "Adam", "weight_decay": 0., "l2_sp": False},
        replay={"cap": None}, execution={"training_master_seed": 7, "selfplay_master_seed": 99},
        extensions={"training_driver": SCHEMA, "scratch_parent": ref.to_dict()}).to_dict()
    job = example()
    job["self_play"]["board_mix"] = weights
    if komis:
        job["self_play"]["komi_mix"] = komis
    job["arena"]["board_size"] = arena_size
    if backend:
        job["self_play"]["search_backend"] = backend
        if backend == gns.PYTHON:
            job["allow_legacy_mcts"] = True
        job["override_reason"] = "Test Torus16 self-play with synthetic weights"
    settings = dict(job["training"], games_per_iteration=8, updates_per_iteration=4,
                    mcts_simulations=1, batch_size=2, replay_generations=2)
    if budgets:
        job["self_play"]["mcts_mix"] = budgets
        settings["parameter_mode"] = job["training"]["parameter_mode"] = "komi_only"
    if golden2:
        job["self_play"].update(referee="golden-2", komi=komi)
    cfg = operator_job._effective(base, settings, job["arena"], job["self_play"])
    assert cfg["self_play"].get("referee") == cfg["arena"].get("referee") == referee
    cfg["execution"].update(device="cpu", workers=len(komis) if komis else 1)
    root, resolved = ProductionLineage(tmp_path).prepare(
        topology="torus9", lineage_id="online", parent=parent, effective_config=EffectiveConfig.from_dict(cfg),
        experiment_id="test", arm_id="test")
    output = OutputLineage("torus9", root.name, root)
    for generation in (1, 2):
        runner = GenerationRunner(production_path_for("torus9"))
        request = ResolvedGenerationInput(parent, generation, resolved, output)
        if budgets and generation == 1:
            from unittest.mock import patch
            from gocube_golden.orchestrator_v2.pause import GenerationPaused, PausePaths, RUNNING, SUSPEND
            signal = PausePaths(root).signal_path
            signal.write_bytes(bytes([RUNNING]))
            original = OrdinaryTrainer.step

            def pause_after_step(trainer, *args, **kwargs):
                row = original(trainer, *args, **kwargs)
                with signal.open("r+b") as stream:
                    stream.write(bytes([SUSPEND]))
                return row

            with _test_authority(), patch.object(OrdinaryTrainer, "step", pause_after_step), pytest.raises(GenerationPaused) as paused:
                runner.run(request)
            assert paused.value.progress["updates"] == 1
            signal.write_bytes(bytes([RUNNING]))
            identities = {p: p.stat().st_mtime_ns for p in (root / "replay").glob("*.identity.json")}
            assert len(identities) == 4
        with _test_authority():
            result = runner.run(request)
        if budgets and generation == 1:
            assert all(p.stat().st_mtime_ns == stamp for p, stamp in identities.items())
        parent = ArtifactResolver(tmp_path).checkpoint(result.checkpoint)
        raw = torch.load(parent.path, weights_only=True)
        assert raw["metadata"]["komi"] == komi
        assert raw["metadata"]["architecture_id"] == architecture
        assert raw["metadata"]["board_targets"] == mix.targets
        assert raw["ordinary_update"] == generation * 4
        for group in raw["optimizer_state_dict"]["param_groups"]:
            state = raw["optimizer_state_dict"]["state"][group["params"][0]]
            active = not budgets or group["name"] == "komi_input.weight"
            assert state["step"] == (1 + generation * 4 if active else 1)
        assert len(raw["replay_buckets"]) == generation
        assert raw["validation_buckets"][0]["generation"] == 1
        train = load_replay(raw["replay_buckets"], split="train", mix=mix)
        held = load_replay(raw["validation_buckets"], split="validation", mix=mix)
        assert len(train) == generation * 8 - len(mix.games) and len(held) == len(mix.games)
        if architecture == MLV_ARCHITECTURE_ID:
            assert {g["komi"] for g in (*train, *held)} == ({float(k) for k in komis} if komis else {komi})
        assert not {g["game_id"] for g in train} & {g["game_id"] for g in held}
        assert {g["pi"].shape[1] for g in train} == {BOARDS[k].action_count for k in weights}
        summary = json.loads((root / f"iter-{generation:02d}-summary.json").read_text())
        metrics = json.loads((root / "training" / f"iter-{generation:02d}.json").read_text())
        assert [row["board_size"] for row in metrics["updates"]] == list(mix.schedule())
        if budgets:
            assert summary["parameter_mode"] == "komi_only" and summary["trainable_parameters"] == 12
            assert summary["games_by_mcts"] == {k: {"2": 2, "3": 2} for k in mix.games}
            assert {(g["komi"], g["mcts_simulations"]) for g in train} == {
                (k, n) for k in (1.5, 4.5) for n in (2, 3)}
            for shard in raw["replay_buckets"][-1]["shards"]:
                identity = json.loads(Path(shard["path"]).with_suffix(".identity.json").read_text())
                assert identity["request"]["mcts_simulations"] == shard["mcts_simulations"]
        for key in mix.games:
            stats = summary["boards"][key]
            assert stats["fresh"]["games"] == mix.games[key] and stats["validation_games"] == 1
            assert stats["updates"] == mix.updates[key]
            assert {"wdl", "policy", "score_mae_points"} <= stats["validation"].keys()
            if generation == 2:
                assert stats["baseline_validation"] == previous[key]["validation"]
        previous = summary["boards"]
    with pytest.raises(ValueError, match="board_mix"):
        load_replay(raw["replay_buckets"], split="train")
    raw["replay_buckets"][0]["shards"][0]["board_size"] = "19"
    with pytest.raises(ValueError, match="contract" if "19" in weights else "Unexpected board"):
        load_replay(raw["replay_buckets"], split="train", mix=mix)
    continued = operator_job.compile_job(
        {**job, "parent": "online/M2", "run_id": "continued"}, runs_root=tmp_path)
    plan = continued["workflow"]["steps"][0]["config"]
    assert f"|komi={komi}|" in plan["arena_profile"]
    assert plan["effective_config"]["replay"]["board_targets"] == mix.targets
    assert "referee=golden-2" in plan["arena_profile"] and plan["arena_profile"].startswith(f"torus{arena_size}|")
    if budgets:
        assert plan["effective_config"]["training"]["trainable_parameters"] == 12
        assert "games_by_mcts" in continued
    if komis:
        return
    if architecture in (KOMI_ARCHITECTURE_ID, MLV_ARCHITECTURE_ID):
        # Same optimizer, fresh training and validation data at the new komi.
        changed = dict(job["self_play"], komi=2.5, board_mix=weights)
        new_cfg = operator_job._effective(operator_job._base_config(parent), settings, job["arena"], changed)
        new_cfg["execution"].update(device="cpu", workers=1)
        new_root, config = ProductionLineage(tmp_path).prepare(
            topology="torus9", lineage_id="changed", parent=parent, effective_config=EffectiveConfig.from_dict(new_cfg),
            experiment_id="test", arm_id="changed")
        with _test_authority():
            result = GenerationRunner(production_path_for("torus9")).run(
                ResolvedGenerationInput(parent, 3, config, OutputLineage("torus9", new_root.name, new_root)))
        saved = torch.load(ArtifactResolver(tmp_path).checkpoint(result.checkpoint).path, weights_only=True)
        assert saved["metadata"]["komi"] == 2.5 and saved["ordinary_update"] == 12
        for split in ("validation_buckets", "replay_buckets"):
            assert [b["generation"] for b in saved[split]] == [3]
    base = operator_job._base_config(parent)
    with pytest.raises(ValueError, match="explicit mix"):
        operator_job._effective(base, settings, job["arena"])
    with pytest.raises(ValueError, match="fresh scratch"):
        operator_job._effective(base, settings, job["arena"], {"board_mix": {"13": 1, "19": 1}})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("architecture", [SCRATCH_ARCHITECTURE_ID, SIZE_ARCHITECTURE_ID])
def test_full_width_cuda_batches_share_adam(tmp_path, architecture):
    """Exercise both 16×128 architectures with synthetic weights and native B64 batches."""
    from gocube_golden.model_factory import model_metadata
    from gocube_golden.orchestrator_v2.scratch_benchmark import synthetic_window
    from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
    from gocube_golden.torus9_adaptation import save_torch

    scratch = ScratchTrainer({
        "architecture_id": architecture,
        "batch_size": 2, "gradient_clip": 1., "initialization_seed": 4, "training_seed": 7,
        "hidden": 128, "blocks": 16, "schedule": {"rates": [.001]},
        "adam": {"beta1": .9, "beta2": .999, "eps": 1e-8, "weight_decay": 0.},
    }, "cpu")
    with _test_authority():
        scratch.step(synthetic_window())
    path = tmp_path / "S1.pt"
    save_torch(path, {"metadata": {**model_metadata(scratch.model), "optimizer_step": 1},
                      "sampler": [7, 2], "model_state_dict": scratch.model.state_dict(),
                      "optimizer_state_dict": scratch.optimizer.state_dict()})
    learner = OrdinaryTrainer(path, seed=7, learning_rate=.000025, batch_size=64, device="cuda")
    with _test_authority():
        for index, board in enumerate(BOARDS.values(), 2):
            game = {"observation": torch.ones(1, *board.observation_shape),
                    "pi": torch.full((1, board.action_count), 1 / board.action_count),
                    "ownership": torch.zeros(1, board.point_count, dtype=torch.long),
                    "score": torch.zeros(1), "z": torch.tensor([[1., 0., 0.]])}
            original = learner.model.input_projection.weight.detach().clone()
            learner.step([game], board=board)
            assert not torch.equal(original, learner.model.input_projection.weight)
            assert all(s["step"] == index for s in learner.optimizer.state.values())
            if architecture == SIZE_ARCHITECTURE_ID:
                assert learner.board_model(board).size_features.is_cuda
                grad = learner.model.size_score.weight.grad
                assert torch.isfinite(grad).all() and bool(grad.any()) == (board != TORUS9)


@pytest.mark.parametrize("size", ["13", "16", "19"])
def test_trace_reconstructs_last_point_and_pass(size):
    from dataclasses import replace
    from gocube_golden import torus9_monolith as core
    from gocube_golden.state import PASS, initial_state
    from gocube_golden.torus9_adaptation import game_targets, validate_game

    board = BOARDS[size]
    n = board.point_count
    actions = (n - 1, PASS, PASS)
    positions = []
    for i, action in enumerate(actions):
        index = n if action == PASS else action
        visits = tuple(int(j == index) for j in range(n + 1))
        positions.append(core.Torus9SelfPlayPosition(
            i + 1, {"trace_prefix": i}, "WHITE" if i == 1 else "BLACK", visits,
            tuple(map(float, visits)), action, i, "actor"))
    game = core.Torus9SelfPlayGameRecord(
        run_id="fixture", game_id="game", profile_id=core.profile_id_for(board),
        profile_fingerprint=board.target_fingerprint(), selfplay_contract_id=core.search_id_for(board),
        selfplay_contract_fingerprint="search", model_checkpoint_label="S1", model_hash="actor",
        checkpoint_artifact_hash="fixture", git_commit="fixture", git_tree="fixture", git_worktree_clean=True,
        master_seed=1, game_seed=2, start_state=core.torus9_state_identity(
            initial_state(topology=board.graph, komi=board.komi), board=board),
        positions=tuple(positions), final_action_trace=actions, formal_result="BLACK", technical_termination=None)
    row = game_targets(game, board=board)
    validate_game(row, board=board)
    assert row["observation"][1, 1, -1] == 1
    assert row["pi"].argmax(1).tolist() == [n - 1, n, n]
    assert row["score"][0].item() == pytest.approx((n - 1.5) / (n + .5))
    with pytest.raises(ValueError, match="trace"):
        replace(game, final_action_trace=(0, PASS, PASS)).validate(board=board)
    with pytest.raises(ValueError, match="trace"):
        replace(game, positions=(replace(positions[0], state={"trace_prefix": 1}),
                                 *positions[1:])).validate(board=board)


def test_single_board_v4_from_historical_scratch(tmp_path):
    from gocube_golden.board_spec import BoardSpec
    from gocube_golden.golden2 import referee_contract

    path = tmp_path / "S1.pt"
    scratch_parent(path, KOMI_ARCHITECTURE_ID)
    ref = CheckpointRef("torus9", "source", path.stem, 0, path.name, file_sha256(path))
    parent = SimpleNamespace(ref=ref, path=path, generation=0)
    base = EffectiveConfig(
        topology="torus9", compatibility={"input_channels": 5, "board_spec": asdict(TORUS9),
            "architecture_id": KOMI_ARCHITECTURE_ID, "target_fingerprint": TORUS9.target_fingerprint()},
        self_play={"komi": 1.5}, training={"optimizer": "Adam", "weight_decay": 0., "l2_sp": False},
        replay={"cap": None}, execution={"training_master_seed": 7, "selfplay_master_seed": 99},
        extensions={"training_driver": SCHEMA, "scratch_parent": ref.to_dict()}).to_dict()
    job = operator_job.parse_job({"schema": operator_job.SCHEMA, "run_id": "single", "parent": "source/S1",
                                  "self_play": {"komi": 3.5, "referee": "golden-2"},
                                  "training": {"games_per_iteration": 2, "updates_per_iteration": 1,
                                               "mcts_simulations": 1, "batch_size": 2}})
    cfg = operator_job._effective(base, job["training"], job["arena"], job["self_play"])
    cfg["execution"].update(device="cpu", workers=1)
    root, config = ProductionLineage(tmp_path).prepare(
        topology="torus9", lineage_id="single", parent=parent, effective_config=EffectiveConfig.from_dict(cfg),
        experiment_id="test", arm_id="single")
    with _test_authority():
        result = GenerationRunner(production_path_for("torus9")).run(
            ResolvedGenerationInput(parent, 1, config, OutputLineage("torus9", root.name, root)))
    saved = torch.load(ArtifactResolver(tmp_path).checkpoint(result.checkpoint).path, weights_only=True)
    board = BoardSpec(9, 9, 3.5)
    contract = board.target_fingerprint(referee_contract(3.5))
    assert saved["metadata"]["target_fingerprint"] == contract
    train, = load_replay(saved["replay_buckets"], split="train", board=board, contract=contract)
    assert train["score"].tolist() == pytest.approx([-3.5 / 81.5, 3.5 / 81.5])
    base["compatibility"]["architecture_id"] = SIZE_ARCHITECTURE_ID
    with pytest.raises(ValueError, match="V4"):
        operator_job._effective(base, job["training"], job["arena"], job["self_play"])


@pytest.mark.parametrize("weights", [None, {}, {"1.5": 1}, {"1.5": 1, "7.5": 1},
                                     {"1.5": True, "2.5": 1}, {"1.5": 1, "3.5": 0}])
def test_invalid_komi_mix(weights):
    with pytest.raises(ValueError, match="komi_mix"):
        operator_job.parse_job(dict(example(), self_play={"komi_mix": weights}))


def test_komi_allocation_and_worker_budget():
    play = {"komi_mix": {"4.5": 1, "1.5": 2}}
    job = dict(example(), self_play=play, execution={"workers": 1})
    with pytest.raises(ValueError, match="worker"):
        operator_job.parse_job(job)
    mix = BoardMix.parse({"9": 1, "16": 1}, 600, 12, komi_mix=play["komi_mix"])
    assert Counter(mix.schedule()) == {"9@1.5": 4, "9@4.5": 2, "16@1.5": 4, "16@4.5": 2}
    waves = list(mix.waves())
    assert [len(w) for w in waves] == [2, 1, 2, 1]
    assert all(len({item[2].komi for item in wave}) == len(wave) for wave in waves)
    assert sorted(i for wave in waves for off, n, _, _ in wave for i in range(off, off+n)) == list(range(600))


def test_generate_only_switch_and_removed_input():
    job = example()
    with pytest.raises(ValueError, match="unknown fields"):
        operator_job.parse_job(dict(job, dataset_only={"seed": 123, "shards": 1}))
    with pytest.raises(ValueError, match="boolean"):
        operator_job.parse_job(dict(job, self_play={"generate_only": 1}))
    job["training"].update(games_per_iteration=2, updates_per_iteration=1)
    play = {"generate_only": True, "komi_mix": {"1.5": 1, "2.5": 1}}
    parsed = operator_job.parse_job(dict(job, self_play=play))
    assert parsed["self_play"]["board_mix"] == {"9": 1}
    assert operator_job.parse_job(parsed) == parsed
    with pytest.raises(ValueError, match="board_mix"):
        operator_job.parse_job(dict(job, self_play=dict(play, generate_only=False)))


@pytest.mark.parametrize("games, expected", [(80, [10, 20, 50]), (81, [10, 20, 51])])
def test_komi_percentages_and_ratios(games, expected):
    for weights in ({"1.5": 1, "2.5": 2, "5.5": 5}, {"5.5": 62.5, "2.5": 25, "1.5": 12.5}):
        for updates in (None, 80):
            mix = BoardMix.parse({"16": 1}, games, updates, komi_mix=weights)
            assert list(mix.games.values()) == expected
            assert sum(mix.games.values()) == games


def test_weighted_replay_generation(tmp_path, monkeypatch):
    from gocube_golden.orchestrator_v2.scratch_benchmark import synthetic_window

    path = tmp_path / "S1.pt"
    scratch_parent(path, MLV_ARCHITECTURE_ID, pass_bias=0.)
    ref = CheckpointRef("torus9", "source", path.stem, 0, path.name, file_sha256(path))
    base = EffectiveConfig(
        topology="torus9", compatibility={"input_channels": 5, "board_spec": asdict(TORUS9),
            "architecture_id": MLV_ARCHITECTURE_ID, "target_fingerprint": TORUS9.target_fingerprint()},
        self_play={"komi": 1.5}, training={"optimizer": "Adam", "weight_decay": 0., "l2_sp": False},
        replay={"cap": None}, execution={"training_master_seed": 7, "selfplay_master_seed": 99},
        extensions={"training_driver": SCHEMA, "scratch_parent": ref.to_dict()})
    parent = SimpleNamespace(ref=ref, path=path, generation=0, effective_config=SimpleNamespace(config=base))
    monkeypatch.setattr(operator_job, "resolve_parent", lambda *a, **kw: parent)
    source = tmp_path / "torus9/archive/past"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text(json.dumps(dict(topology="torus9", lineage_id="past", status="ARCHIVED")))
    sample = synthetic_window()[0]
    games = [dict({k: t[i:i+1] for k, t in sample.items() if torch.is_tensor(t)},
                  game_id=str(i), actor_hash="actor", contract=sample["contract"],
                  split="train" if i else "validation") for i in range(20)]
    shard = source / "games.pt"
    torch.save(dict(games=games, actor_hash="actor", contract=sample["contract"]), shard)
    job = json.loads(Path("configs/operator/v5-replay-sources.json").read_text())
    job["training"].update(games_per_iteration=2, updates_per_iteration=5, batch_size=2, mcts_simulations=2)
    history, _ = job["replay_sources"]["datasets"]
    history["shards"] = [dict(path=shard.name, sha256=file_sha256(shard))]
    job["replay_sources"]["datasets"] = [history]
    job["execution"] = {"workers": 1}
    plan = operator_job.compile_job(job, runs_root=tmp_path)
    cfg = plan["workflow"]["steps"][0]["config"]["effective_config"]
    cfg["execution"].update(device="cpu")
    root, config = ProductionLineage(tmp_path).prepare(
        topology="torus9", lineage_id="single", parent=parent, effective_config=EffectiveConfig.from_dict(cfg),
        experiment_id="test", arm_id="single")
    with _test_authority():
        result = GenerationRunner(production_path_for("torus9")).run(
            ResolvedGenerationInput(parent, 1, config, OutputLineage("torus9", root.name, root)))
    saved = torch.load(ArtifactResolver(tmp_path).checkpoint(result.checkpoint).path, weights_only=True)
    assert all(state["step"] == 6 for state in saved["optimizer_state_dict"]["state"].values())
    report = json.loads((root / "training/iter-01.json").read_text())
    assert Counter(row["source"] for row in report["updates"]) == {"online": 3, "history": 2}
    panel = report["performance"]["replay_sources"]["datasets"]["history"]
    assert panel["validation_games"] == 1 and panel["training_games"] == 19
    assert "wdl" in panel["validation"]


@pytest.mark.parametrize("mode", ["komi_only", "komi_and_heads"])
def test_parameter_modes_resume_and_unfreeze(tmp_path, mode):
    torch.set_num_threads(1)
    initial = tmp_path / "S1.pt"
    raw = scratch_parent(initial, MLV_ARCHITECTURE_ID)
    opts = dict(seed=7, learning_rate=.001, batch_size=2)
    learner = OrdinaryTrainer(initial, parameter_mode=mode, **opts)
    game = {"contract": TORUS9.target_fingerprint(), "observation": torch.ones(1, 5, 81),
            "pi": torch.full((1, 82), 1/82), "ownership": torch.zeros(1, 81, dtype=torch.long),
            "score": torch.tensor([79.5 / 81.5]), "z": torch.tensor([[1., 0., 0.]])}
    with _test_authority():
        metrics = learner.step([game])
    assert {"policy", "ownership", "wdl", "score"} <= metrics["losses"].keys()
    assert learner.model.komi_input.weight.grad.abs().sum() > 0
    for i, (name, p) in enumerate(learner.model.named_parameters()):
        active = name == "komi_input.weight" or (mode == "komi_and_heads" and not name.startswith(
            ("blocks.", "output_norm.", "input_projection.", "size_input.")))
        assert p.requires_grad == active
        state = learner.optimizer.state[p]
        assert state["step"] == 1 + active
        if not active:
            assert p.grad is None and torch.equal(p, raw["model_state_dict"][name])
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(state[key], raw["optimizer_state_dict"]["state"][i][key])
    checkpoint = tmp_path / "saved.pt"
    learner.save(checkpoint, parent={"sha256": file_sha256(initial)}, replay_buckets=[], config_hash="test")
    resumed = OrdinaryTrainer(checkpoint, **opts)
    assert resumed.parameter_mode == mode
    with _test_authority():
        resumed.step([game])
        learner.step([game])
    for p, q in zip(resumed.model.parameters(), learner.model.parameters()):
        assert torch.equal(p, q)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(resumed.optimizer.state[p][key], learner.optimizer.state[q][key])
    full = OrdinaryTrainer(checkpoint, parameter_mode="full", **opts)
    trunk = full.model.input_projection.weight
    assert torch.equal(full.optimizer.state[trunk]["exp_avg"], raw["optimizer_state_dict"]["state"][0]["exp_avg"])
    with _test_authority():
        full.step([game])
    assert full.optimizer.state[trunk]["step"] == 2
    assert full.optimizer.state[full.model.komi_input.weight]["step"] == 3
    full.save(tmp_path / "full.pt", parent={"sha256": file_sha256(checkpoint)}, replay_buckets=[], config_hash="full")
    assert OrdinaryTrainer(tmp_path / "full.pt", **opts).parameter_mode == "full"


def test_mcts_plan_rounding_resume_and_admission():
    play = {"komi_mix": {"1.5": 1, "2.5": 1}, "mcts_mix": {"32": .25, "128": .75}}
    mix = BoardMix.parse({"9": 1}, 402, 4, **play)
    assert mix.budgets == {k: {"32": 50, "128": 151} for k in mix.games}
    restored = BoardMix.parse({"9": 1}, 402, 4, **json.loads(json.dumps(play, sort_keys=True)))
    assert list(restored.waves()) == list(mix.waves())
    assert restored.shard_budgets == mix.shard_budgets == {0: 128, 128: 128, 151: 32, 201: 128, 329: 128, 352: 32}
    job = operator_job.parse_job(dict(example(), self_play=play))
    assert job["self_play"]["search_mode"] == "fixed"
    with pytest.raises(ValueError, match="mcts_mix"):
        operator_job.parse_job(dict(example(), self_play=dict(play, search_mode="pcr")))
    for bad in (None, {}, {"1": 1}, {"01": 2, "2": 1}, {"0": 1, "3": 2},
                {"4": True, "8": 1}, {"1": 1, "8": float("inf")}):
        with pytest.raises(ValueError, match="mcts_mix"):
            operator_job.parse_job(dict(example(), self_play={"mcts_mix": bad}))
    with pytest.raises(ValueError, match="parameter_mode"):
        operator_job.parse_job(dict(example(), training={"parameter_mode": "none"}))


def test_legacy_full_checkpoint_and_mode_validation(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path / "S1.pt"
    scratch_parent(path)
    with pytest.raises(ValueError, match="parameter_mode"):
        OrdinaryTrainer(path, learning_rate=.001, seed=7, parameter_mode="komi_only")
    trainer = OrdinaryTrainer(path, learning_rate=.001, seed=7)
    saved = tmp_path / "saved.pt"
    trainer.save(saved, config_hash="legacy", parent={"sha256": file_sha256(path)}, replay_buckets=[])
    raw = torch.load(saved, weights_only=True)
    del raw["frozen_steps"], raw["metadata"]["parameter_mode"], raw["metadata"]["trainable_parameters"]
    legacy = tmp_path / "legacy.pt"
    torch.save(raw, legacy)
    loaded = OrdinaryTrainer(legacy, learning_rate=.001, seed=7)
    assert loaded.parameter_mode == "full" and all(p.requires_grad for p in loaded.model.parameters())


def test_adaptation_notification():
    from gocube_golden.orchestrator_v2.operator_messages import format_training_started
    cfg = SimpleNamespace(training={"parameter_mode": "komi_only", "trainable_parameters": 128},
                          self_play={"mcts_mix": {"64": 3, "128": 1}, "mcts_simulations": 200})
    text = format_training_started(topology="torus9", lineage_id="test", parent_label="M1", network="V5",
                                   effective_config=cfg, arena_cadence=1, arena_config=SimpleNamespace(games=2))
    assert "komi_only" in text and "Trainable parameters: 128" in text
    assert "64 × 3" in text and "128 × 1" in text and "200 sims" not in text


def test_scheduled_komi_cycles():
    from gocube_golden.orchestrator_v2.board_mix import scheduled_komi
    for weights in ({"1.5": 1, "5.5": 5}, {"6.5": 4, "2.5": 3, "1.5": 2}):
        size = sum(weights.values())
        scaled = {k: 2*w for k, w in reversed(weights.items())}
        draws = []
        for i in range(size * 3):
            key, counts = scheduled_komi(weights, i)
            assert (key, counts) == scheduled_komi(scaled, i)
            assert Counter(draws) == +Counter(counts)
            draws.append(key)
        assert draws == draws[:size] * 3
        assert Counter(draws[:size]) == weights
        assert all(a != b for a, b in zip(draws, draws[1:]) if a == "1.5")


@pytest.mark.parametrize("weights", [None, [], {}, {"1.5": 1}, {"1.5": 1, "7.5": 1},
                                     {"1.5": True, "2.5": 1}, {"1.5": 1, "3.5": 0},
                                     {"1.5": 1.5, "2.5": 1}, {"1.5": 1, "2.5": -1}])
def test_invalid_komi_schedule(weights):
    with pytest.raises(ValueError, match="komi_schedule"):
        operator_job.parse_job(dict(example(), self_play={"komi_schedule": weights}))


@pytest.mark.parametrize("extra", [{"komi_mix": {"1.5": 1, "4.5": 1}}, {"komi_cycle": [1.5, 4.5]},
                                   {"generate_only": True}, {"board_mix": {"16": 1}}])
def test_schedule_conflicts(extra):
    with pytest.raises(ValueError, match="komi_schedule"):
        operator_job.parse_job(dict(example(), self_play=dict(extra, komi_schedule={"1.5": 1, "4.5": 1})))


@pytest.mark.parametrize("window", [1, 2])
@pytest.mark.parametrize("round_mode", [False, True])
def test_schedule_resume_and_uniform_replay(tmp_path, monkeypatch, window, round_mode):
    from gocube_golden.orchestrator_v2.pause import GenerationPaused, PausePaths, RUNNING, SUSPEND
    from gocube_golden.torus9_five_channel_training import board_mix
    from gocube_golden.orchestrator_v2.production_entrypoint import launch_operator_job
    torch.set_num_threads(1)
    path = tmp_path / "S1.pt"
    scratch_parent(path, MLV_ARCHITECTURE_ID)
    ref = CheckpointRef("torus9", "source", path.stem, 0, path.name, file_sha256(path))
    base = EffectiveConfig(
        topology="torus9", compatibility={"input_channels": 5, "board_spec": asdict(TORUS9),
            "architecture_id": MLV_ARCHITECTURE_ID, "target_fingerprint": TORUS9.target_fingerprint()},
        self_play={"komi": 1.5}, training={"optimizer": "Adam", "weight_decay": 0., "l2_sp": False},
        replay={"cap": None}, execution={"training_master_seed": 7, "selfplay_master_seed": 99},
        extensions={"training_driver": SCHEMA, "scratch_parent": ref.to_dict()})
    parent = SimpleNamespace(ref=ref, path=path, generation=0, effective_config=SimpleNamespace(config=base))
    monkeypatch.setattr(operator_job, "resolve_parent", lambda *a, **kw: parent)
    job = json.loads(Path("configs/operator/v5-torus9-komi-schedule.json").read_text())
    job["training"].update(games_per_iteration=3, updates_per_iteration=3, batch_size=8,
                           mcts_simulations=1, replay_generations=window)
    job["self_play"]["komi_schedule"]["5.5"] = 1
    if round_mode:
        job["self_play"]["komi_schedule"] = {"4.5": 1, "5.5": 1, "6.5": 1}
        job["self_play"]["komi_round"] = True
        job["training"]["games_per_iteration"] = 9
    full = launch_operator_job(job, runs_root=tmp_path, check_only=True)
    execution = full["resolved"]["workflow"]["steps"][0]["config"]["effective_config"]["execution"]
    assert execution["workers"] == 16 and execution["active_games_per_worker"] == 8
    assert execution["inference_batch_cap"] == 64
    job["execution"]["workers"] = 1
    check = launch_operator_job(job, runs_root=tmp_path, check_only=True)
    assert check["state"] == "VALIDATED"
    plan = check["resolved"]
    assert next(iter(plan["komi_schedule_preview"].values())) == ([[4.5, 5.5, 6.5]] * 12 if round_mode else [1.5, 5.5] * 6)
    cfg = plan["workflow"]["steps"][0]["config"]["effective_config"]
    assert cfg["arena"]["komi"] == 1.5
    cfg["execution"].update(device="cpu")
    root, resolved = ProductionLineage(tmp_path).prepare(
        topology="torus9", lineage_id="scheduled", parent=parent, effective_config=EffectiveConfig.from_dict(cfg),
        experiment_id="test", arm_id="test")
    signal = PausePaths(root).signal_path
    signal.write_bytes(bytes([RUNNING]))
    for generation, komi in enumerate((1.5, 5.5), 1):
        request = ResolvedGenerationInput(parent, generation, resolved, OutputLineage("torus9", root.name, root))
        runner = GenerationRunner(production_path_for("torus9"))
        round_parent = parent.ref.to_dict()
        if generation == 2:
            original = OrdinaryTrainer.step

            def pause_after_step(trainer, *args, **kwargs):
                row = original(trainer, *args, **kwargs)
                with signal.open("r+b") as stream:
                    stream.write(bytes([SUSPEND]))
                return row

            with monkeypatch.context() as patch, _test_authority(), pytest.raises(GenerationPaused) as paused:
                patch.setattr(OrdinaryTrainer, "step", pause_after_step)
                runner.run(request)
            assert paused.value.progress["updates"] == 1
            identities = {p: p.stat().st_mtime_ns for p in (root / "replay").glob("*.identity.json")}
            assert len(identities) == (6 if round_mode else 2)
            signal.write_bytes(bytes([RUNNING]))
        with _test_authority():
            result = runner.run(request)
        parent = ArtifactResolver(tmp_path).checkpoint(result.checkpoint)
        raw = torch.load(parent.path, weights_only=True)
        assert raw["ordinary_update"] == generation * 3
        shards = raw["replay_buckets"][-1]["shards"]
        expected_komi = [4.5, 5.5, 6.5] if round_mode else [komi]
        assert [(shard["komi"], shard["games"]) for shard in shards] == [(k, 3) for k in expected_komi]
        mix = board_mix(resolved.config, generation)
        games = load_replay(raw["replay_buckets"], split="train", mix=mix)
        expected_train_games = 2 * min(window, generation)
        if round_mode:
            expected_train_games = 9 * min(window, generation) - (3 if generation <= window else 0)
            manifests = [json.loads(p.read_text())["request"]
                         for p in (root / "replay").glob(f"g{generation:04d}-*.identity.json")]
            assert len(manifests) == 3
            assert all(m["parent"] == round_parent for m in manifests)
        assert len(games) == expected_train_games
        assert all(g["komi"] == expected_komi[-1] for g in games[-2:])
        last_komi = expected_komi[-1]
        assert all(g["score"].tolist() == pytest.approx([-last_komi/81.5, last_komi/81.5]) for g in games[-2:])
        summary = json.loads((root / f"iter-{generation:02d}-summary.json").read_text())
        if round_mode:
            assert summary["komi_round"] == expected_komi
            assert list(summary["fresh_by_komi"]) == ["9@4.5", "9@5.5", "9@6.5"]
            assert len(raw["validation_buckets"]) == 1
        else:
            assert summary["current_komi"] == komi
        stats = summary["positions_by_komi"]
        assert sum(row["sampled"] for row in stats.values()) == 24
        positions = [str(g["komi"]) for g in games for _ in g["score"]]
        report = json.loads((root / f"training/iter-{generation:02d}.json").read_text())
        for row in report["updates"]:
            rng = random.Random(7 + row["update"])
            assert row["sampled_by_komi"] == Counter(rng.choice(positions) for _ in range(8))
        assert sum(row["available"] for row in stats.values()) == games.positions
        if generation == 2:
            assert all(p.stat().st_mtime_ns == stamp for p, stamp in identities.items())
            assert stats["5.5"]["sampled"] > 0
            if not round_mode:
                assert (stats["1.5"]["sampled"] > 0) == (window == 2)
                assert len(raw["validation_buckets"]) == 2

def test_schedule_status_from_committed_generations():
    from gocube_golden.orchestrator_v2.operator_pause import _komi_status
    job = operator_job.parse_job(json.loads(Path("configs/operator/v5-torus9-komi-schedule.json").read_text()))
    lineage = {"parent_checkpoint": {"generation": 101}, "last_committed_generation": 109,
               "active_generation": 110}
    assert _komi_status(job, lineage) == {"current_komi": 1.5, "next_komi": 5.5,
                                          "games_by_komi": {"1.5": 64, "5.5": 448}}
    lineage.update(last_committed_generation=110, active_generation=None)
    assert _komi_status(job, lineage)["games_by_komi"] == {"1.5": 128, "5.5": 448}


def test_schedule_cap_does_not_reserve_positions():
    from gocube_golden.torus9_five_channel_training import OrdinaryReplayWindow, capped_windows, komi_position_counts
    window = OrdinaryReplayWindow.from_games([{"komi": k, "score": [0, 0]} for k in (1.5, 5.5, 1.5)])
    capped, = capped_windows((window,), 1, 3, 1)
    stats = komi_position_counts(capped, [], {"1.5": 1, "5.5": 5})
    assert [v["available"] for v in stats.values()] == [4, 2]
    assert sorted(v["after_cap"] for v in stats.values()) == [0, 1]
