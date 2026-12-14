"""Size signals, symmetry and checkpoint identity on isolated synthetic positions."""
import pytest
import torch

from gocube_golden.board_spec import BoardSpec, TORUS9, TORUS9_RULES
from gocube_golden.model_factory import (
    extend_rule_inputs, load_model, model_metadata, new_model, shared_board_model,
)
from gocube_golden.state import initial_state
from gocube_golden.torus9_m137_5ch import (
    KOMI_ARCHITECTURE_ID, SIZE_ARCHITECTURE_ID, SizeConditionedGraphNet,
    Torus9M137FiveChannelEvaluator, build_five_channel_observation,
)


def network(hidden=16, blocks=2):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8)
        return new_model(hidden=hidden, blocks=blocks, architecture_id=SIZE_ARCHITECTURE_ID)


def empty(board):
    state = initial_state(topology=board.graph, komi=board.komi)
    return build_five_channel_observation(state, board)


def test_empty_tori_distinguishable_with_one_set_of_parameters():
    source = network(128, 16)
    params = dict(source.named_parameters())
    assert sum(p.numel() for name, p in params.items() if name.startswith("size_")) == 266
    predictions = []
    for n in (9, 13, 16, 19):
        board = BoardSpec(n, n, 1.5)
        model = shared_board_model(source, board)
        assert all(p is params[k] for k, p in model.named_parameters())
        assert model.size_features.tolist() == pytest.approx([(n - 9) / 10, 1 - 81.5 / (n*n + .5)])
        x = empty(board)
        assert x.shape == (5, n*n)
        with torch.no_grad():
            policy, wdl, ownership, score = model.forward_auxiliary(x)
            assert all(torch.equal(a, b) for a, b in zip(model(x), (policy, wdl)))
            torch.testing.assert_close(policy[:, :-1], policy[:, :1].expand(-1, n*n))
            torch.testing.assert_close(ownership, ownership[:, :1].expand(-1, n*n, -1))
            predictions.append((wdl.softmax(1)[0, 0].item(), score.item(), policy[0, -1].item()))
    for values in zip(*predictions):
        assert len({round(v, 6) for v in values}) == 4


@torch.no_grad()
def test_constant_margin_and_independent_wdl_pass_biases():
    source = network()
    source.size_input.weight.zero_()
    source.size_wdl_pass.weight.copy_(torch.tensor([[1., 0.], [0., 0.], [-1., 0.], [0., 1.]]))
    # A single linear correction should represent +7.5 points on every board.
    q = 7.5 / TORUS9.score_scale
    source.score_head[-1].weight.zero_()
    source.score_head[-1].bias.fill_(q)
    source.size_score.weight.copy_(torch.tensor([[0., -q]]))
    p9, v9 = source(empty(TORUS9))
    for n in (9, 13, 16, 19):
        board = BoardSpec(n, n, 1.5)
        model = shared_board_model(source, board)
        policy, wdl, _, score = model.forward_auxiliary(empty(board))
        s, r = model.size_features.tolist()
        torch.testing.assert_close(wdl - v9, torch.tensor([[s, 0., -s]]))
        torch.testing.assert_close(policy[:, :1], p9[:, :1])
        torch.testing.assert_close(policy[:, -1], p9[:, -1] + r)
        assert score.item() * board.score_scale == pytest.approx(7.5)


def test_translation_equivariance_and_gradients():
    model = shared_board_model(network(), BoardSpec(13, 13, 1.5))
    x = empty(model.board).repeat(2, 1, 1)
    x[0, 0, 12] = x[1, 1, 0] = 1
    x[:, 4] -= x[:, 0] + x[:, 1]
    indices = torch.arange(169).reshape(13, 13).roll((3, 1), (0, 1)).flatten()
    policy, wdl, ownership, score = model.forward_auxiliary(x)
    p, v, o, s = model.forward_auxiliary(x[:, :, indices])
    torch.testing.assert_close(p[:, :-1], policy[:, indices])
    torch.testing.assert_close(p[:, -1], policy[:, -1])
    torch.testing.assert_close(v, wdl)
    torch.testing.assert_close(o, ownership[:, indices])
    torch.testing.assert_close(s, score)
    (policy[:, -1].sum() + wdl[:, 0].sum() + ownership[:, 0, 0].sum() + score.sum()).backward()
    for layer in (model.size_input, model.size_wdl_pass, model.size_score):
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum(dim=0).min() > 0


def test_checkpoint_rebuilds_geometry_and_rejects_ambiguous_v3():
    model = network()
    raw = {"metadata": model_metadata(model), "model_state_dict": model.state_dict()}
    assert "size_features" not in raw["model_state_dict"]
    assert isinstance(load_model(raw), SizeConditionedGraphNet)
    with pytest.raises(ValueError, match="five-channel"):
        new_model(hidden=16, blocks=2, board=TORUS9_RULES, architecture_id=SIZE_ARCHITECTURE_ID)
    with pytest.raises(ValueError, match="Rule conditioning"):
        extend_rule_inputs(model)
    with pytest.raises(ValueError, match="board_spec"):
        load_model({**raw, "metadata": {k: v for k, v in raw["metadata"].items() if k != "board_spec"}})
    with pytest.raises(RuntimeError, match="size_features"):
        load_model({**raw, "model_state_dict": {**model.state_dict(), "size_features": torch.ones(2)}})
    raw["metadata"]["architecture_config"]["size_conditioning"]["features"].reverse()
    with pytest.raises(ValueError, match="architecture"):
        load_model(raw)


@pytest.mark.parametrize("size", [9, 13, 16, 19])
def test_komi_feature_sign_gradient_and_restoration(size):
    source = new_model(hidden=16, blocks=2, architecture_id=KOMI_ARCHITECTURE_ID)
    a, b = (shared_board_model(source, BoardSpec(size, size, k)) for k in (1.5, 3.5))
    x = empty(a.board).repeat(2, 1, 1)
    x[1, 2] = -1
    assert torch.equal(x[0], empty(b.board))
    with torch.no_grad():
        source.komi_input.weight.fill_(0.25)
    delta = b.project_input(x) - a.project_input(x)
    expected = torch.tensor([-0.5, 0.5]).view(2, 1, 1) / size
    torch.testing.assert_close(delta, expected.expand_as(delta))
    assert a.komi_input.weight is b.komi_input.weight
    policy, wdl = b(x)
    assert not torch.equal(wdl, a(x)[1])
    (policy[0, -1] + wdl[0, 0]).backward()
    assert source.komi_input.weight.grad.abs().sum() > 0
    raw = {"metadata": model_metadata(b), "model_state_dict": b.state_dict()}
    restored = load_model(raw)
    assert restored.board.komi == 3.5
    with pytest.raises(ValueError, match="komi"):
        Torus9M137FiveChannelEvaluator(restored).evaluate(initial_state(topology=a.board.graph, komi=1.5))
    torch.testing.assert_close(restored(x), (policy, wdl))
    raw["metadata"]["komi"] = 1.5
    with pytest.raises(ValueError, match="komi"):
        load_model(raw)
