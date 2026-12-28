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


@pytest.mark.parametrize("n", [9, 13, 16, 19])
@torch.no_grad()
def test_search_and_brier_use_actual_area_threshold_for_both_colors(n):
    from types import SimpleNamespace
    from gocube_golden.multi_value import KOMI
    from gocube_golden.orchestrator_v2.learning_curve import row_metrics
    from gocube_golden.torus9_adaptation import AdaptationTrainer

    source = _model()
    source.area_logit.weight.zero_()  # Uniform integer margin, analytic win probability.
    source.value_head[-1].weight.zero_()
    source.value_head[-1].bias.copy_(torch.tensor([30., 0., 0.]))
    x = _obs(n)
    points = n * n
    batch = dict(observation=x, pi=torch.full((2, points + 1), 1 / (points + 1)),
                 z=torch.tensor([[0., 0., 1.], [1., 0., 0.]]),
                 ownership=torch.full((2, points), 2, dtype=torch.long),
                 score=torch.zeros(2))
    for komi in KOMI:
        actor = inference_board_model(source, BoardSpec(n, n, komi))
        black = (points - int(komi)) / (2 * points + 1)
        expected = torch.tensor([[black, 0., 1 - black], [1 - black, 0., black]])
        policy, logits = actor(x)
        torch.testing.assert_close(logits.softmax(1), expected)
        train_policy, direct, *_ = actor.forward_training(x)
        torch.testing.assert_close(policy, train_policy)
        assert torch.all(direct.softmax(1)[:, 0] == 1)
        trainer = SimpleNamespace(model=actor)
        losses, metrics = AdaptationTrainer.losses(trainer, batch, evaluation_metrics=True)
        brier = (expected - batch['z']).square().sum(1)
        direct_brier = (direct.softmax(1) - batch['z']).square().sum(1)
        rows = row_metrics(trainer, batch)
        for key, target in (('brier', brier), ('brier_area', brier), ('brier_wdl', direct_brier)):
            torch.testing.assert_close(metrics[key], target.mean())
            torch.testing.assert_close(rows[key], target)
        torch.testing.assert_close(losses['wdl'], -(batch['z'] * direct.log_softmax(1)).sum(1).mean())


@torch.no_grad()
def test_search_version_roundtrip_and_legacy_board_transfer():
    source = _model()
    source.area_logit.weight.zero_()
    source.value_head[-1].weight.zero_()
    source.value_head[-1].bias.copy_(torch.tensor([30., 0., 0.]))
    raw = {"metadata": model_metadata(source), "model_state_dict": source.state_dict()}
    assert raw["metadata"]["architecture_config"]["multi_value"]["search"] == "area-tail-all-komi-v1"
    current = load_model(raw)
    source.search_mode = "primary-at-1.5-else-area-tail-v1"
    legacy_meta = model_metadata(source)
    assert legacy_meta["model_hash"] != raw["metadata"]["model_hash"]
    legacy = load_model(dict(raw, metadata=legacy_meta))
    for transfer in (inference_board_model, shared_board_model):
        x = _obs(13)
        board = BoardSpec(13, 13, 1.5)
        old = transfer(legacy, board)
        assert old(x)[1].softmax(1)[0, 0] == 1
        _, direct, _, _, area = old.forward_training(x)
        errors = old.brier_rows(x, direct, area, torch.tensor([[1., 0., 0.], [0., 0., 1.]]))
        assert torch.equal(errors['brier'], errors['brier_wdl'])
        assert not torch.equal(errors['brier'], errors['brier_area'])
        assert transfer(current, board)(x)[1].softmax(1)[0, 0] < .5
        board = BoardSpec(13, 13, 2.5)
        torch.testing.assert_close(transfer(legacy, board)(x)[1], transfer(current, board)(x)[1])
    legacy_meta["architecture_config"]["multi_value"]["search"] = "unrecognized"
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_model(dict(raw, metadata=legacy_meta))


def test_brier_groups_pool_positions_without_mixing_size_or_komi():
    from gocube_golden.torus9_five_channel_training import brier_by_condition

    def scores(wdl, area):
        return dict(brier_wdl=wdl, brier_area=area, brier=area)

    rows = brier_by_condition([
        (BoardSpec(16, 16, 2.5), scores(1., 0.), 1),
        (BoardSpec(16, 16, 5.5), scores(.2, .4), 2),
        (BoardSpec(19, 19, 2.5), scores(.3, .8), 1),
        (BoardSpec(16, 16, 2.5), scores(0., 1.), 3),
    ])
    assert rows == {
        "16@2.5": dict(positions=4, **scores(.25, .75)),
        "16@5.5": dict(positions=2, **scores(.2, .4)),
        "19@2.5": dict(positions=1, **scores(.3, .8)),
    }
