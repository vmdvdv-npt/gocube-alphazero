"""Topology, shared-head contracts and optimizer continuation for the NBT torus model."""
import io

import pytest
import torch

from gocube_golden.board_spec import BoardSpec, TORUS9
from gocube_golden.model_factory import (
    inference_board_model, load_model, model_metadata, new_model, shared_board_model,
)
from gocube_golden.torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID


@pytest.fixture(autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(previous)


def _model():
    return new_model(hidden=192, blocks=5, board=TORUS9, architecture_id=KATAGO_NBT_ARCHITECTURE_ID)


def _obs(n):
    # Keep the player-to-move plane constant across the board as the GoCube encoder does.
    x = torch.randn(2, 5, n*n)
    x[0, 2].fill_(1)
    x[1, 2].fill_(-1)
    return x


def _shift(t, n, amount):
    batch, points, *tail = t.shape
    assert points == n*n
    return t.reshape(batch, n, n, *tail).roll(amount, (1, 2)).reshape_as(t)


@pytest.mark.parametrize("n", [9, 13, 16, 19])
def test_periodic_all_heads_and_search(n):
    original = _model()
    board = BoardSpec(n, n, 1.5 if n == 9 else 5.5)
    model = inference_board_model(original, board)
    x = _obs(n)
    point = n*n
    with torch.inference_mode():
        p, w, o, s, a = model.forward_training(x)
        ps, ws = model(x)
        assert [list(t.shape) for t in (p, w, o, s, a)] == [
            [2, point+1], [2, 3], [2, point, 3], [2], [2, 2*point+1],
        ]
        # Avoid equivariance passing vacuously for a constant/unwired spatial trunk.
        assert p[:, :-1].std(dim=1).min() > 1e-6
        assert o.std(dim=1).max() > 1e-6
        for delta in ((1, 0), (0, -1), (n//2, n//2+1)):
            shifted = _shift(x.transpose(1, 2), n, delta).transpose(1, 2)
            pp, ww, oo, ss, aa = model.forward_training(shifted)
            pp_search, ww_search = model(shifted)
            for actual, expected in (
                (pp[:, :-1], _shift(p[:, :-1], n, delta)), (pp[:, -1], p[:, -1]),
                (ww, w), (oo, _shift(o, n, delta)), (ss, s), (aa, a),
                (pp_search[:, :-1], _shift(ps[:, :-1], n, delta)),
                (pp_search[:, -1], ps[:, -1]), (ww_search, ws),
            ):
                assert torch.isfinite(actual).all()
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


def _step(model, optim, x, board):
    view = shared_board_model(model, board)
    assert all(p is dict(model.named_parameters())[name] for name, p in view.named_parameters())
    optim.zero_grad(set_to_none=True)
    loss = sum(v.square().mean() for v in view.forward_training(x))
    assert torch.isfinite(loss)
    loss.backward()
    # No dead inherited V5 graph blocks or orphan parameters in the optimizer.
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    optim.step()
    return loss.detach()


def test_different_board_batches_checkpoint_and_exact_next_update():
    model = _model()
    opt = torch.optim.Adam(model.parameters(), lr=2e-5)
    _step(model, opt, _obs(16), BoardSpec(16, 16, 5.5))
    fp = io.BytesIO()
    torch.save({"metadata": model_metadata(model), "model_state_dict": model.state_dict(),
                "adam": opt.state_dict(), "rng": torch.get_rng_state()}, fp)
    fp.seek(0)
    payload = torch.load(fp, map_location="cpu", weights_only=True)
    restored = load_model(payload)
    restored_opt = torch.optim.Adam(restored.parameters())
    restored_opt.load_state_dict(payload["adam"])
    torch.set_rng_state(payload["rng"])
    x = _obs(9)
    expected = _step(model, opt, x, TORUS9)
    torch.set_rng_state(payload["rng"])
    actual = _step(restored, restored_opt, _obs(9), TORUS9)
    assert torch.equal(actual, expected)
    for a, b in zip(model.parameters(), restored.parameters()):
        assert torch.equal(a, b)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(opt.state[a][key], restored_opt.state[b][key])
