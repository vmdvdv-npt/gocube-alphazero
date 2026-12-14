"""Synthetic Golden area labels and V5 inference, without production data."""
import json
import math
from dataclasses import replace

import pytest
import torch

from gocube_golden import multi_value as mv
from gocube_golden.board_spec import BoardSpec, TORUS9
from gocube_golden.golden2 import Golden2SearchAdapter, referee_contract
from gocube_golden.model_factory import load_model, model_metadata, new_model, shared_board_model
from gocube_golden.neural import model_hash
from gocube_golden.rules import apply_action
from gocube_golden.search import SearchSettings, SearchTree, SequentialPUCT
from gocube_golden.state import initial_state
from gocube_golden.torus9_adaptation import AdaptationTrainer, validate_game
from gocube_golden.torus9_five_channel_training import OrdinaryTrainer
from gocube_golden.torus9_m137_5ch import (
    MLV_ARCHITECTURE_ID, KOMI_ARCHITECTURE_ID, Torus9M137FiveChannelEvaluator,
    build_five_channel_observation,
)
from tools.arena_profiles import get_profile


def model(board=TORUS9, architecture=MLV_ARCHITECTURE_ID):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(113)
        return new_model(board=board, hidden=16, blocks=2, architecture_id=architecture)


def historical():
    obs = torch.zeros(2, 5, 81)
    obs[:, 4] = 1
    obs[0, 2] = 1
    obs[1, 2] = -1
    ownership = torch.full((2, 81), 2)
    ownership[0, :4], ownership[1, :4] = 0, 1
    visits = torch.arange(82).repeat(2, 1)
    return dict(contract=TORUS9.target_fingerprint(), observation=obs, ownership=ownership,
                visits=visits, legal=torch.ones_like(visits, dtype=torch.bool),
                pi=visits / visits.sum(1, keepdim=True), score=torch.tensor([2.5, -2.5]) / 81.5,
                z=torch.tensor([[1., 0., 0.], [0., 0., 1.]]))


def test_exact_area_from_replay_and_six_labels():
    game = historical()
    validate_game(game)
    assert mv.KOMI == (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)
    area = mv.area_margin(game["ownership"])
    color = game["observation"][:, 2, 0]
    assert area.tolist() == [4, -4]
    assert (area * color).tolist() == [4, 4]
    assert mv.outcome_labels(area, color).tolist() == [[0, 0, 0, 2, 2, 2], [2, 2, 2, 0, 0, 0]]
    for change in ({"contract": None}, {"komi": None}, {"komi": 2.5},
                   {"score": game["score"].neg()}, {"z": game["z"].flip(0)}):
        with pytest.raises(ValueError):
            validate_game({**game, **change})


@pytest.mark.parametrize("points", [81, 169, 256, 361])
def test_endpoints_ties_normalization_and_order(points):
    logits = torch.full((3, 2 * points + 1), -1000.)
    logits[0, 0] = logits[1, -1] = logits[2, points + 4] = 0
    black = torch.ones(3)
    probs = mv.score_wdl(logits, black)
    assert probs[0, :, 2].eq(1).all() and probs[1, :, 0].eq(1).all()
    assert probs[2, :, 0].tolist() == [1, 1, 1, 0, 0, 0]
    assert mv.score_wdl(logits, black, 4)[2, 0].tolist() == [0, 1, 0]
    logits.normal_()
    b = mv.score_wdl(logits, black)
    w = mv.score_wdl(logits.flip(1), -black)
    torch.testing.assert_close(b, w.flip(-1))
    torch.testing.assert_close(b.sum(2), torch.ones(3, 6))
    assert b[:, :, 1].eq(0).all()
    assert (b[:, 1:, 0] <= b[:, :-1, 0]).all()
    assert (w[:, 1:, 0] >= w[:, :-1, 0]).all()
    losses = mv.distribution_losses(logits, torch.tensor([-points, points, 4]), black)
    assert all(torch.isfinite(x) for x in losses.values())


def test_joint_loss_masks_and_extreme_tail_gradients():
    logits = torch.zeros(2, 163, requires_grad=True)
    side = torch.tensor([1., -1.])
    valid = torch.tensor([True, False])
    labels = torch.zeros(2, 6, dtype=torch.bool)
    labels[:, 0] = True
    losses = mv.distribution_losses(logits, torch.tensor([4, 999]), side,
                                    area_mask=valid, label_mask=labels)
    assert losses["area_nll"].item() == pytest.approx(math.log(163))
    assert losses["mlv_nll"].item() == pytest.approx(-math.log(80 / 163))
    sum(losses.values()).backward()
    assert logits.grad[0, 85] < 0 and logits.grad[1].eq(0).all()
    assert logits.grad[0, 0] > 0
    logits.grad = None
    masked = mv.distribution_losses(logits, torch.tensor([999, -999]), side, area_mask=valid & False)
    sum(masked.values()).backward()
    assert sum(masked.values()).item() == 0 and logits.grad.eq(0).all()

    extreme = torch.zeros(2, 163)
    extreme[0, 0] = extreme[1, -1] = 2000.
    extreme.requires_grad_()
    loss = mv.distribution_losses(extreme, torch.tensor([81, -81]), side)["mlv_nll"]
    loss.backward()
    assert loss > 1000 and torch.isfinite(extreme.grad).all()
    assert extreme.grad[0, -1] < 0 and extreme.grad[1, 0] < 0


def test_factual_heads_and_policy_are_unchanged():
    legacy, v5 = model(architecture=KOMI_ARCHITECTURE_ID), model()
    batch = historical()
    before = {k: x.clone() for k, x in batch.items() if torch.is_tensor(x)}
    trainer = AdaptationTrainer.__new__(AdaptationTrainer)
    old, _ = trainer.losses(batch, model=legacy)
    new, _ = trainer.losses(batch, model=v5)
    assert set(new) - set(old) == {"mlv_nll", "area_nll"}
    for k in old:
        torch.testing.assert_close(new[k], old[k], rtol=0, atol=0)
    for k, tensor in before.items():
        assert torch.equal(tensor, batch[k])
    sum(new.values()).backward()
    for p in v5.parameters():
        assert p.grad is not None and p.grad.isfinite().all()
    assert v5.area_logit.weight.grad.abs().sum() > 0
    assert v5.komi_input.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("size", mv.BOARD_SIZES)
def test_shared_geometry_symmetry_checkpoint_and_arena(tmp_path, size):
    source = model()
    board = BoardSpec(size, size, 5.5)
    view = shared_board_model(source, board)
    assert all(p is dict(source.named_parameters())[key] for key, p in view.named_parameters())
    obs = torch.randn(2, *board.observation_shape)
    obs[0, 2], obs[1, 2] = 1, -1
    perm = torch.arange(board.point_count).view(size, size).rot90().roll(1, 0).flatten()
    p, v, o, s, logits = view.forward_training(obs)
    assert logits.shape == (2, 2 * size**2 + 1)
    assert view.architecture_config["heads"]["area_logits"] == [logits.size(1)]
    expected = torch.cat([p[:, perm], p[:, -1:]], 1), v, o[:, perm], s, logits
    torch.testing.assert_close(view.forward_training(obs[:, :, perm]), expected)

    path = tmp_path / "model.pt"
    meta = model_metadata(view, referee=referee_contract(board.komi))
    torch.save({"metadata": meta, "model_state_dict": view.state_dict()}, path)
    payload = torch.load(path, weights_only=True)
    restored = load_model(payload, expected_board=board)
    assert "area_coordinates" not in payload["model_state_dict"]
    torch.testing.assert_close(restored.forward_training(obs), (p, v, o, s, logits))
    payload["metadata"]["architecture_config"]["multi_value"]["komi"].pop()
    with pytest.raises(ValueError, match="architecture"):
        load_model(payload)

    # Arena must evaluate the historical checkpoint at the match condition.
    meta = model_metadata(source)
    torch.save({"metadata": meta, "model_state_dict": source.state_dict()}, path)
    path.with_suffix(".metadata.json").write_text(json.dumps(meta))
    profile = get_profile(f"torus{size}|komi=5.5|5ch|referee=golden-2")
    actor = profile.load_parent_model(profile.load_identity(path), torch.device("cpu"))
    assert actor.board == board
    policy, wdl = profile.infer_batch(actor, obs, torch.device("cpu"))
    torch.testing.assert_close(policy, p.softmax(1))
    torch.testing.assert_close(wdl, mv.score_wdl(logits, obs[:, 2, 0])[:, 4])
    with pytest.raises(ValueError, match="komi"):
        profile.infer_batch(source, obs, torch.device("cpu"))


@torch.no_grad()
def test_search_uses_factual_primary_or_real_komi_tail_and_flips_once():
    source = model()
    source.area_logit.weight.zero_()  # uniform distribution for closed-form checks
    source.value_head[-1].weight.zero_()
    source.value_head[-1].bias.copy_(torch.tensor([30., 0., 0.]))
    tree = SearchTree(tree_reuse=True)
    hashes, targets, states = set(), set(), set()
    for komi in mv.KOMI:
        board = replace(TORUS9, komi=komi)
        actor = shared_board_model(source, board)
        evaluator = Torus9M137FiveChannelEvaluator(actor)
        state = initial_state(topology=board.graph, komi=komi)
        hashes.add(model_hash(actor))
        targets.add(board.target_fingerprint(referee_contract(komi)))
        states.add(state.state_key)
        assert not tree.prepare_root(state).expanded
        obs = build_five_channel_observation(state, board)
        assert actor.forward_training(obs)[1].softmax(1)[0, 0] == 1
        root = evaluator.evaluate(state)
        wins = 81 - int(komi)
        if komi == 1.5:
            assert root.wdl[0] == pytest.approx(1)
        else:
            assert root.wdl == pytest.approx((wins / 163, 0., 1 - wins / 163))
        result = SequentialPUCT(SearchSettings(simulations=1, tree_reuse=True),
                                adapter=Golden2SearchAdapter(), tree=tree).search(state, evaluator)
        child = apply_action(state, result.action).after
        q, = (q for q in result.root_q if q is not None)
        assert q == pytest.approx(-1. if komi == 1.5 else 2 * wins / 163 - 1, abs=2e-7)
        if komi != 1.5:
            assert evaluator.evaluate(child).wdl[0] == pytest.approx(1 - wins / 163)
            with pytest.raises(ValueError, match="komi"):
                evaluator.evaluate(initial_state(topology=board.graph, komi=1.5))
    assert len(hashes) == len(targets) == len(states) == 6


def test_replay_view_requires_known_and_matching_factual_condition():
    game = historical()
    OrdinaryTrainer.check_replay_view(model(), [game])
    other = model(replace(TORUS9, komi=2.5))
    for batch in ([game], [dict(game, contract=None)], [dict(game, komi=2.5)]):
        with pytest.raises(ValueError, match="contract"):
            OrdinaryTrainer.check_replay_view(other, batch)
    with pytest.raises(ValueError, match="contract"):
        OrdinaryTrainer.check_replay_view(model(), [game, dict(game, komi=2.5)])


def test_invalid_v5_metadata_and_conditions():
    for komi in (0.5, 3, 7, 8.5):
        with pytest.raises(ValueError, match="komi"):
            model(replace(TORUS9, komi=komi))
    with pytest.raises(ValueError, match="square"):
        model(BoardSpec(17, 17, 1.5))
    net = model()
    for key in ("komi", "board_spec", "target_fingerprint"):
        metadata = model_metadata(net)
        del metadata[key]
        with pytest.raises(ValueError):
            load_model({"metadata": metadata, "model_state_dict": net.state_dict()})


@pytest.mark.parametrize("komi", [1.5, 6.5])
def test_v5_arena_torus16_inference_only(komi, tmp_path):
    source = model().eval()
    board = BoardSpec(16, 16, komi)
    path = tmp_path / "synthetic.pt"
    meta = model_metadata(source)
    torch.save({"metadata": meta, "model_state_dict": source.state_dict()}, path)
    path.with_suffix(".metadata.json").write_text(json.dumps(meta))
    profile = get_profile(f"torus16|komi={komi}|5ch|backends=daoqi-native-v1,golden-python")
    actor = profile.load_parent_model(profile.load_identity(path), torch.device("cpu"))
    assert actor.board == board and not actor.training
    assert not any(p.requires_grad for p in actor.parameters())
    torch.testing.assert_close(dict(actor.named_parameters()), dict(source.named_parameters()), rtol=0, atol=0)
    obs = torch.zeros(2, 5, 256)
    obs[0, 2], obs[1, 2] = 1, -1
    p, v, _, _, area = actor.forward_training(obs)
    assert p.shape == (2, 257) and area.shape == (2, 513)
    policy, wdl = profile.infer_batch(actor, obs, torch.device("cpu"))
    torch.testing.assert_close(policy, p.softmax(1))
    expected = v.softmax(1) if komi == 1.5 else mv.score_wdl(area, obs[:, 2, 0])[:, -1]
    torch.testing.assert_close(wdl, expected)
    learner = shared_board_model(source, board)
    assert all(p.requires_grad for p in learner.parameters())
