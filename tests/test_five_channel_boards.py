"""Synthetic board transfer, inference, self-play, targets and training."""
from dataclasses import asdict, replace

import pytest
import torch

from gocube_golden.board_spec import BoardSpec, TORUS9
from gocube_golden.model_factory import load_model, model_metadata, new_model
from gocube_golden.neural import model_hash
from gocube_golden.orchestrator_v2.execution_permit import _test_authority
from gocube_golden.orchestrator_v2.scratch_training import ScratchTrainer
from gocube_golden.state import PASS, initial_state
from gocube_golden.topology import TORUS_9X9
from gocube_golden.torus9_adaptation import game_targets, save_torch, selfplay, validate_game
from gocube_golden.torus9_five_channel_training import OrdinaryTrainer
from gocube_golden.torus9_m137_5ch import SCRATCH_ARCHITECTURE_ID, Torus9M137FiveChannelEvaluator


def scratch_parent(path, architecture_id=SCRATCH_ARCHITECTURE_ID, *, pass_bias=50.):
    trainer = ScratchTrainer({
        "architecture_id": architecture_id,
        "batch_size": 2, "gradient_clip": 1., "initialization_seed": 4, "training_seed": 7,
        "hidden": 12, "blocks": 2, "schedule": {"rates": [.001]},
        "adam": {"beta1": .89, "beta2": .99, "eps": 1e-7, "weight_decay": 0.},
    }, "cpu")
    with torch.no_grad():
        trainer.model.pass_policy.bias.fill_(pass_bias)
    game = {"contract": TORUS9.target_fingerprint(), "observation": torch.ones(1, 5, 81), "pi": torch.full((1, 82), 1/82),
            "ownership": torch.zeros(1, 81, dtype=torch.long),
            "score": torch.tensor([79.5 / 81.5]), "z": torch.tensor([[1., 0., 0.]])}
    with _test_authority():
        trainer.step([game])
    meta = model_metadata(trainer.model)
    # Pre-board_spec offline artifacts must still be valid.
    if architecture_id == SCRATCH_ARCHITECTURE_ID:
        del meta["board_spec"], meta["observation_channels"], meta["training_ready"]
    raw = {"metadata": {**meta, "optimizer_step": 1}, "sampler": [7, 2],
           "model_state_dict": trainer.model.state_dict(), "optimizer_state_dict": trainer.optimizer.state_dict()}
    save_torch(path, raw)
    return raw


@pytest.mark.parametrize("size", [9, 13, 16, 19])
def test_board_transfer_selfplay_and_resume(tmp_path, size):
    torch.set_num_threads(1)
    board = BoardSpec(width=size, height=size, komi=1.5 if size == 9 else 2.5)
    n = size * size
    path = tmp_path / "S1.pt"
    raw = scratch_parent(path)
    learner = OrdinaryTrainer(path, learning_rate=.0001, batch_size=2, seed=7,
                              transfer_to=board if size != 9 else None)
    model = learner.model
    assert model.board == board
    for name, p in model.named_parameters():
        assert torch.equal(p, raw["model_state_dict"][name])
        assert learner.optimizer.state[p]["step"] == 1
    assert learner.optimizer.param_groups[0]["betas"] == (.89, .99)
    assert model.blocks[0].message.neighbors[0].tolist() == [n-size, 1, size, size-1]
    heads = model.forward_auxiliary(torch.ones(2, 5, n))
    assert [tuple(x.shape) for x in heads] == [(2, n+1), (2, 3), (2, n, 3), (2,)]
    evaluator = Torus9M137FiveChannelEvaluator(model)
    result = evaluator.evaluate(initial_state(topology=board.graph, komi=board.komi))
    assert len(result.policy) == n+1 and result.policy[-1] > .99
    # Publish the transferred actor before recording its artifact identity.
    actor = tmp_path / "actor.pt"
    learner.save(actor, config_hash="fixture", parent={}, replay_buckets=[])
    with _test_authority(topology=board.name):
        games = selfplay(model, checkpoint=actor, run_id="fixture", ids=["test"], seed=17,
                         device="cpu", workers=1, simulations=1)
        record, = games.records
        assert record.final_action_trace == (PASS, PASS), record.error
        game = game_targets(record, board=board)
        validate_game(game, board=board)
        assert game["observation"].shape == (2, 5, n)
        assert game["ownership"].shape == (2, n)
        assert game["pi"].shape == (2, n+1)
        assert torch.allclose(game["score"] * (n + .5), torch.tensor([-board.komi, board.komi]))
        with pytest.raises(ValueError, match="contract"):
            validate_game(game, board=replace(board, komi=3.5))
        learner.step([game])
    child = tmp_path / "child.pt"
    learner.save(child, config_hash="fixture", parent={}, replay_buckets=[])
    loaded = OrdinaryTrainer(child, learning_rate=.0001, seed=7)
    assert model_hash(model) == model_hash(loaded.model)
    assert loaded.model.board == board
    assert all(state["step"] == 2 for state in loaded.optimizer.state.values())


def test_same_size_wrong_geometry_and_tampering():
    assert TORUS9.graph == TORUS_9X9
    a, b = BoardSpec(13, 9, 2.5), BoardSpec(9, 13, 2.5)
    assert a.target_fingerprint() != b.target_fingerprint()
    model = new_model(board=a, hidden=12, blocks=2)
    raw = {"model_state_dict": model.state_dict(), "metadata": model_metadata(model)}
    with pytest.raises(ValueError, match="board"):
        load_model(raw, expected_board=b)
    with pytest.raises(ValueError, match="architecture"):
        load_model({**raw, "metadata": {**raw["metadata"], "board_spec": asdict(b)}})
    with pytest.raises(ValueError, match="normalization"):
        replace(a, score_normalization="unknown")
    with pytest.raises(ValueError, match="channel"):
        replace(a, input_channels=6)
    with pytest.raises(ValueError, match="architecture"):
        load_model({**raw, "metadata": {**raw["metadata"], "observation_shape": [5, 81]}})
    with pytest.raises(ValueError, match="shape|size mismatch"):
        model(torch.ones(1, 5, 81))
    model.blocks[0].message.neighbors.zero_()
    raw["metadata"] = model_metadata(model)
    with pytest.raises(ValueError, match="neighbors"):
        load_model(raw)


@pytest.mark.parametrize("board", [TORUS9, BoardSpec(13, 13, 2.5), BoardSpec(16, 16, 3.5), BoardSpec(19, 19, 3.5)])
def test_generation_uses_selected_board_for_shards_and_child(tmp_path, board):
    from types import SimpleNamespace
    from gocube_golden.artifact_graph import CheckpointRef, EffectiveConfig
    from gocube_golden.artifact_resolver import ArtifactResolver
    from gocube_golden.orchestrator_v2.generation_runner import (
        GenerationRunner, OutputLineage, ResolvedGenerationInput,
    )
    from gocube_golden.orchestrator_v2.production_lineage import ProductionLineage
    from gocube_golden.orchestrator_v2.topology_binding import production_path_for
    from gocube_golden.provenance import file_sha256
    from gocube_golden.torus9_five_channel_training import SCHEMA, load_replay

    torch.set_num_threads(1)
    path = tmp_path / "S1.pt"
    scratch_parent(path)
    if board != TORUS9:
        learner = OrdinaryTrainer(path, seed=7, learning_rate=.0001, transfer_to=board)
        path = tmp_path / "M0.pt"
        learner.save(path, config_hash="fixture", parent={}, replay_buckets=[], validation_buckets=[])
    ref = CheckpointRef(board.name, "source", path.stem, 0, path.name, file_sha256(path))
    source = SimpleNamespace(ref=ref, path=path, generation=0)
    cfg = EffectiveConfig(
        topology=board.name, compatibility={"input_channels": 5, "board_spec": asdict(board),
                                            "target_fingerprint": board.target_fingerprint()},
        self_play={"komi": board.komi, "games_per_iteration": 2, "mcts_simulations": 1},
        training={"batch_size": 2, "optimizer": "Adam", "weight_decay": 0., "l2_sp": False,
                  "learning_rate": .0001, "optimizer_steps_per_iteration": 1},
        replay={"cap": None, "generations": 1},
        execution={"device": "cpu", "workers": 1, "training_master_seed": 7, "selfplay_master_seed": 99},
        extensions={"training_driver": SCHEMA, "validation_buckets": []})
    root, resolved = ProductionLineage(tmp_path).prepare(
        topology=board.name, lineage_id="online", parent=source, effective_config=cfg,
        experiment_id="test", arm_id="test")
    output = OutputLineage(board.name, root.name, root)
    with _test_authority(topology=board.name):
        result = GenerationRunner(production_path_for(board.name)).run(
            ResolvedGenerationInput(source, 1, resolved, output))
    child = ArtifactResolver(tmp_path).checkpoint(result.checkpoint)
    assert child.node.parent == ref and child.topology == board.name
    raw = torch.load(child.path, weights_only=True)
    assert raw["ordinary_update"] == 1
    assert set(raw["clock_origin"].values()) == {1}
    assert raw["metadata"]["board_spec"] == asdict(board)
    train, = load_replay(raw["replay_buckets"], split="train", board=board)
    heldout, = load_replay(raw["validation_buckets"], split="validation", board=board)
    assert train["game_id"] != heldout["game_id"]
    assert train["pi"].shape == (2, board.action_count)


def test_legacy_fingerprints_and_parameter_order():
    """Reference digests from e3604d5 with synthetic, exactly representable weights."""
    from gocube_golden.torus9_adaptation import AdaptationModel, FINGERPRINT
    from gocube_golden.torus9_m137_5ch import Torus9M137FiveChannelGraphNet

    assert FINGERPRINT == "sha256:068f8a4b98190e8bf84529a774499592dc5203d533c11f0dd346c125e16de9b8"
    models = [
        (Torus9M137FiveChannelGraphNet(), "3de70a50ff324e74e42c2040ff40e031e485063a100a5b55d5c614057c80bc15"),
        (AdaptationModel(), "9718ba67b2314d6695b6a5a8e0b713dd6e94e4a343309d29c2574cc178bb2965"),
        (new_model(hidden=128, blocks=8), "ea3c5e46e56bd1532ec9b465664796fa5ab76e824c12c1d9806a316bafd748fe"),
    ]
    for model, digest in models:
        with torch.no_grad():
            for index, parameter in enumerate(model.parameters()):
                parameter.fill_(index / 128)
        assert model_hash(model) == "sha256:" + digest
        meta = {"architecture_id": model.architecture_id, "architecture_config": model.architecture_config,
                "observation_shape": [5, 81], "model_hash": model_hash(model)}
        if model.architecture_config["training_ready"]:
            meta.update(target_fingerprint=FINGERPRINT, komi=1.5)
        loaded = load_model({"metadata": meta, "model_state_dict": model.state_dict()})
        assert model_hash(loaded) == model_hash(model)


@pytest.mark.parametrize("corruption", ["step", "param_id", "seed", "moment", "blocks", "heads"])
def test_invalid_scratch_transition_fails_before_training(tmp_path, corruption):
    raw = scratch_parent(tmp_path / "original.pt")
    state = raw["optimizer_state_dict"]
    config = raw["metadata"]["architecture_config"]
    if corruption == "step":
        state["state"][0]["step"].fill_(1.25)
    elif corruption == "param_id":
        state["param_groups"][0]["params"] = [1]
    elif corruption == "seed":
        raw["sampler"][0] += 1
    elif corruption == "moment":
        state["state"][0]["exp_avg_sq"].fill_(-1)
    elif corruption == "blocks":
        config["blocks"] += 1
    else:
        config["heads"]["policy"] = [81]
    path = tmp_path / "corrupt.pt"
    save_torch(path, raw)
    with pytest.raises((ValueError, RuntimeError)):
        OrdinaryTrainer(path, seed=7, learning_rate=.0001)


def test_online_scratch_architecture_loads_through_serving_catalog(tmp_path):
    from alphazero.envs.gocube.integration.catalog import CheckpointCatalog
    from alphazero.envs.gocube.integration.golden_models import GoldenCheckpointLoader
    from gocube_golden.process_supervision import atomic_write_json

    path = tmp_path / "S1.pt"
    scratch_parent(path)
    learner = OrdinaryTrainer(path, learning_rate=.0001, seed=7)
    root = tmp_path / "online"
    learner.save(root / "checkpoints/M2.pt", config_hash="fixture", parent={}, replay_buckets=[])
    atomic_write_json(root / "manifest.json", {"lineage_id": "online", "status": "ACTIVE"})
    manifest = tmp_path / "publication.json"
    atomic_write_json(manifest, {"schema": "gocube-production-checkpoint-publication-v1",
                                 "entries": [{"topology": "torus9", "lineage_id": "online",
                                              "checkpoint_ranges": [[2, 2]]}]})
    catalog = CheckpointCatalog(str(root), publication_manifest=str(manifest))
    _, playable = GoldenCheckpointLoader(catalog).load("online@2")
    assert model_hash(playable.network) == model_hash(learner.model)
    assert not playable.network.training


@pytest.mark.parametrize("size", [9, 13, 16, 19])
def test_replay_corruption(size):
    board = BoardSpec(size, size, 1.5 if size == 9 else 2.5)
    n = board.point_count
    obs = torch.zeros(2, 5, n)
    obs[0, 2] = 1
    obs[1, 2] = -1
    obs[:, 4] = 1
    score = (n + board.komi) / board.score_scale
    game = dict(contract=board.target_fingerprint(), observation=obs,
                legal=torch.ones(2, n + 1, dtype=torch.bool),
                visits=torch.ones(2, n + 1, dtype=torch.long),
                pi=torch.full((2, n + 1), 1 / (n + 1)),
                z=torch.tensor([[0., 0., 1.], [1., 0., 0.]]),
                ownership=torch.stack([torch.ones(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)]),
                score=torch.tensor([-score, score]))
    validate_game(game, board=board)  # all white, legal absolute score above one
    for key, value in game.items():
        if isinstance(value, torch.Tensor):
            with pytest.raises(ValueError, match="dtype"):
                validate_game({**game, key: value.double()}, board=board)
    for channel, value in enumerate([.5, -1, 0, 2, .5]):
        bad = obs.clone()
        bad[0, channel, 0] = value
        with pytest.raises(ValueError, match="observation"):
            validate_game(dict(game, observation=bad), board=board)
    for channel, value in [(2, -1), (3, 1), (4, 0), (0, 1)]:
        bad = obs.clone()
        bad[0, channel, 0] = value
        with pytest.raises(ValueError, match="observation"):
            validate_game(dict(game, observation=bad), board=board)
    for bad in [100., -100., 0., -.1, score]:
        with pytest.raises(ValueError, match="Score"):
            validate_game(dict(game, score=torch.tensor([bad, score])), board=board)
    with pytest.raises(ValueError, match="WDL"):
        validate_game(dict(game, z=game["z"].flip(0)), board=board)
    draw = replace(board, komi=0.)
    validate_game(dict(game, contract=draw.target_fingerprint(), ownership=torch.full_like(game["ownership"], 2),
                       z=torch.tensor([[0., 1., 0.]] * 2), score=torch.zeros(2)), board=draw)

    # Same final map from opposite perspectives, with all other points neutral.
    ownership = torch.full_like(game["ownership"], 2)
    ownership[:, :2] = torch.tensor([[0, 1], [1, 0]])
    mixed = dict(game, ownership=ownership,
                 score=torch.tensor([-board.komi, board.komi]) / board.score_scale)
    validate_game(mixed, board=board)
    ownership[1, :2] = ownership[1, :2].flip(0)  # preserves area, score and WDL
    with pytest.raises(ValueError, match="Inconsistent terminal ownership"):
        validate_game(mixed, board=board)

def test_16x128_job_transfers_one_checkpoint_to_larger_boards(tmp_path):
    import json
    from pathlib import Path

    from gocube_golden.orchestrator_v2.operator_job import parse_job
    from gocube_golden.orchestrator_v2.scratch_benchmark import synthetic_window

    root = Path(__file__).resolve().parents[1]
    job = parse_job(json.loads((root / "configs/operator/torus9-offline-scratch-16x128.json").read_text()))
    cfg = job["offline_scratch"]
    assert (cfg["blocks"], cfg["hidden"]) == (16, 128)
    assert "initial_checkpoint" not in cfg
    trainer = ScratchTrainer({**cfg, "batch_size": 2}, "cpu")
    with _test_authority():
        trainer.step(synthetic_window())
    assert sum(p.numel() for p in trainer.model.parameters()) == 848393
    path = tmp_path / "S1.pt"
    seed = cfg["training_seed"]
    save_torch(path, {"metadata": {**model_metadata(trainer.model), "optimizer_step": 1},
                      "sampler": [seed, 2], "model_state_dict": trainer.model.state_dict(),
                      "optimizer_state_dict": trainer.optimizer.state_dict()})
    source = dict(trainer.model.named_parameters())
    for size in (13, 16, 19):
        board = BoardSpec(size, size, komi=1.5)
        learner = OrdinaryTrainer(path, learning_rate=.0001, seed=seed, transfer_to=board)
        assert learner.model.board == board
        for name, param in learner.model.named_parameters():
            assert torch.equal(param, source[name])
            for key in ("exp_avg", "exp_avg_sq", "step"):
                assert torch.equal(learner.optimizer.state[param][key], trainer.optimizer.state[source[name]][key])
        with torch.no_grad():
            outputs = learner.model.forward_auxiliary(torch.zeros(1, *board.observation_shape))
        assert [tuple(t.shape) for t in outputs] == [
            (1, size * size + 1), (1, 3), (1, size * size, 3), (1,)]
        assert all(torch.isfinite(t).all() for t in outputs)
