"""Exact-shape Arena graph, scoring safety, and fallback tests."""
from dataclasses import replace

import pytest
import torch

from gocube_golden.board_spec import BoardSpec
from gocube_golden.torus9_m137_5ch import MultiValueGraphNet
from tools.arena_engine import ArenaExecutionConfig, _ServiceTimeline, _throughput, _PendingModelQueue, _batch_ready_at
from tools.arena_inference import (
    _ArenaForward,
    clear_arena_inference_owner_cache,
    infer_policy_wdl_batch,
)
from tools.arena_profiles.torus9 import Torus9ArenaProfile
from tools.arena_profiles import get_profile
from gocube_golden.orchestrator_v2.topology_binding import torus_profile


cuda = pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(), reason="NVIDIA CUDA required"
)


@pytest.fixture(autouse=True)
def isolated_owners():
    clear_arena_inference_owner_cache()
    yield
    clear_arena_inference_owner_cache()


def profile_for(size, komi):
    return get_profile(torus_profile(size=size, komi=komi, simulations=64,
                                     five_channel=True, reuse=False, referee="golden-2"))


def toy(batch, *, graph=True):
    return infer_policy_wdl_batch(
        _TOY, batch, torch.device("cpu"), observation_shape=(3,), policy_size=3,
        wdl_size=3, forward_key="toy", forward_policy_wdl_logits=lambda _, x: (x, x), cuda_graphs=graph,
    )


_TOY = torch.nn.Identity()


def test_cpu_keeps_eager_forward_and_validates_output():
    for rows in (64, 63, 96):
        batch = torch.randn(rows, 3)
        result = toy(batch)
        assert not result.timing["cuda_graph_replayed"]
        assert result.timing["cuda_graph_outcome"] == "unsupported_device"
        assert torch.equal(result.policy, batch.softmax(1))
    assert toy(torch.ones(64, 3), graph=False).timing["cuda_graph_outcome"] == "disabled"
    with pytest.raises(ValueError, match="finite float32"):
        toy(torch.full((64, 3), float("nan")))


def test_new_option_defaults_off():
    assert ArenaExecutionConfig().cuda_graphs is False
    with pytest.raises(ValueError, match="boolean"):
        ArenaExecutionConfig(cuda_graphs=1).validate_base()


@pytest.mark.parametrize("size", [9, 16])
@pytest.mark.parametrize("komi", [1.5, 5.5])
def test_board_condition_is_correct_on_cpu(size, komi):
    board = BoardSpec(size, size, komi)
    profile = profile_for(size, komi)
    profile.cuda_graphs = True
    model = MultiValueGraphNet(hidden=12, blocks=2, board=board).eval()
    batch = torch.randn(2, *profile.observation_shape)
    actual = profile.infer_batch(model, batch, torch.device("cpu"))
    with torch.inference_mode():
        assert all(torch.equal(x, y.softmax(1)) for x, y in zip(actual, model(batch)))
    assert profile.last_infer_timing["cuda_graph_outcome"] == "unsupported_device"
    with pytest.raises(ValueError, match="komi mismatch"):
        profile_for(size, 2.5).infer_batch(model, batch, torch.device("cpu"))


@cuda
@pytest.mark.parametrize("size", [9, 16])
@pytest.mark.parametrize("komi", [1.5, 5.5])
def test_alternating_models_and_sizes_match_eager_without_output_aliasing(size, komi):
    device = torch.device("cuda")
    profile = profile_for(size, komi)
    profile.cuda_graphs = True
    profile.inference_device_timing = True
    board = BoardSpec(size, size, komi)
    models = [MultiValueGraphNet(hidden=12, blocks=2, board=board).to(device).eval() for _ in range(2)]
    saved = []
    seen = set()
    for i, rows in enumerate((1, 64, 96, 64, 37, 96, 63, 64)):
        batch = torch.randn(rows, *profile.observation_shape)
        for j, model in enumerate(models):
            with torch.inference_mode():
                expected = tuple(head.softmax(1).cpu() for head in model(batch.to(device)))
            actual = profile.infer_batch(model, batch, device)
            key = (rows, j)
            assert profile.last_infer_timing["cuda_graph_replayed"] == (key in seen)
            assert profile.last_infer_timing["forward_device_ms"] > 0
            if rows in (64, 96):
                seen.add(key)
            saved.append((expected, actual))
    for expected, actual in saved:
        for eager, captured in zip(expected, actual):
            assert torch.equal(eager, captured)
    # The same Python instance with another valid condition must not replay
    # the old board's scalar coefficients or choose its now-wrong WDL head.
    komi = 3.5
    models[0].board = replace(board, komi=komi)
    new = profile_for(size, komi)
    new.cuda_graphs = True
    batch = torch.randn(64, *new.observation_shape)
    for expected_status in ("validated_capture", "replay"):
        actual = new.infer_batch(models[0], batch, device)
        assert new.last_infer_timing["cuda_graph_outcome"] == expected_status
        with torch.inference_mode():
            eager = tuple(head.softmax(1).cpu() for head in models[0](batch.to(device)))
        assert all(torch.equal(a, b) for a, b in zip(actual, eager))


@cuda
def test_mismatched_capture_disables_only_its_shape(caplog):
    captures = []

    def deliberately_different(batch):
        if torch.cuda.is_current_stream_capturing() and batch.shape[0] == 64:
            captures.append(True)
            return batch + 2, batch - 1
        return batch + 1, batch - 1

    forward = _ArenaForward(deliberately_different, enabled=True, supported=True)
    with torch.inference_mode():
        for rows, expected in ((64, "eager_logits_mismatch"), (96, "validated_capture"),
                               (64, "eager_logits_mismatch"), (96, "replay")):
            batch = torch.randn(rows, 3, device="cuda")
            policy, wdl = forward(batch)
            assert forward.outcome == expected
            assert torch.equal(policy, batch + 1)
    assert captures == [True]
    assert "logits differ" in caplog.text


@cuda
def test_graph_replay_still_rejects_nonfinite_logits():
    model = torch.nn.Identity().eval()
    def run(batch):
        return infer_policy_wdl_batch(
            model, batch, torch.device("cuda"), observation_shape=(3,), policy_size=3,
            wdl_size=3, forward_key="toy", forward_policy_wdl_logits=lambda _, x: (x.sqrt(), x + 1),
            cuda_graphs=True,
        )

    assert not run(torch.ones(64, 3)).timing["cuda_graph_replayed"]
    assert run(torch.ones(64, 3)).timing["cuda_graph_replayed"]
    with pytest.raises(ValueError, match="invalid probabilities"):
        run(-torch.ones(64, 3))


@cuda
def test_real_cuda_errors_fail_closed(monkeypatch):
    forward = _ArenaForward(lambda x: (x, x), enabled=True, supported=True)
    def fail(_):
        raise RuntimeError("CUDA error: illegal memory access")
    monkeypatch.setattr(forward, "_prepare", fail)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        forward(torch.zeros(64, 3, device="cuda"))


def test_queue_fill_interval_and_gpu_service_do_not_double_count():
    queue = _PendingModelQueue()
    for at in (2, 4, 5):
        queue.append({"rows": 32, "broker_received_at": at})
    assert _batch_ready_at(queue, 64, 3) == 4
    assert _batch_ready_at(queue, 64, 1) == 3
    assert _batch_ready_at(queue, 192, 5) == 7
    timeline = _ServiceTimeline()
    timeline.append(0, 1)
    timeline.append(1.5, 2.5)
    timeline.append(3, 5)
    assert timeline.overlap(2, 5) == 2.5
    assert timeline.overlap(2, 4) == 1.5
    report = _throughput([5, 3, 4], 2, 0)
    assert report["time_to_last_game_sec"] == 3
    assert report["bulk_first_90pct_seconds"] == 2
    assert report["tail_last_10pct_seconds"] == 1
