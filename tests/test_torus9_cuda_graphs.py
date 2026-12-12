"""Synthetic arena forwards only. No checkpoints, games or production workers."""
import pytest
import torch

from gocube_golden.torus9_m137_5ch import ScratchGraphNet
from tools.arena_inference import (
    _ArenaForward,
    clear_arena_inference_owner_cache,
    infer_policy_wdl_batch,
)
from tools.arena_profiles.torus9 import Torus9ArenaProfile


cuda = pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(), reason="NVIDIA CUDA required"
)


@pytest.fixture(autouse=True)
def isolated_owners():
    clear_arena_inference_owner_cache()
    yield
    clear_arena_inference_owner_cache()


def test_cpu_keeps_eager_forward_and_validates_output():
    def logits(model, batch):
        return batch, batch

    model = torch.nn.Identity()

    def run(batch):
        return infer_policy_wdl_batch(
            model, batch, torch.device("cpu"), observation_shape=(3,), policy_size=3,
            wdl_size=3, forward_key="toy", forward_policy_wdl_logits=logits, cuda_graph_rows=64,
        )

    for rows in (64, 63, 64):
        batch = torch.randn(rows, 3)
        result = run(batch)
        assert not result.timing["cuda_graph_replayed"]
        assert torch.equal(result.policy, batch.softmax(1))
    with pytest.raises(ValueError, match="finite float32"):
        run(torch.full((64, 3), float("nan")))


@cuda
def test_alternating_models_and_sizes_match_eager_without_output_aliasing():
    device = torch.device("cuda")
    profile = Torus9ArenaProfile(five_channel=True, komi=1.5)
    models = [ScratchGraphNet(hidden=128, blocks=16).to(device).eval() for _ in range(2)]
    saved = []
    for i, rows in enumerate((1, 64, 64, 37, 64, 63, 64)):
        batch = torch.randn(rows, 5, 81)
        for model in models:
            with torch.inference_mode():
                expected = tuple(head.softmax(1).cpu() for head in model(batch.to(device)))
            actual = profile.infer_batch(model, batch, device)
            assert profile.last_infer_timing["cuda_graph_replayed"] == (rows == 64 and i > 1)
            saved.append((expected, actual))
    for expected, actual in saved:
        for eager, captured in zip(expected, actual):
            assert torch.equal(eager, captured)


@cuda
def test_mismatched_capture_disables_graph_permanently(caplog):
    captures = []

    def deliberately_different(batch):
        if torch.cuda.is_current_stream_capturing():
            captures.append(True)
            return batch + 2, batch - 1
        return batch + 1, batch - 1

    forward = _ArenaForward(deliberately_different, 4)
    with torch.inference_mode():
        for _ in range(3):
            batch = torch.randn(4, 3, device="cuda")
            policy, wdl = forward(batch)
            assert not forward.replayed
            assert torch.equal(policy, batch + 1)
            assert torch.equal(wdl, batch - 1)
    assert captures == [True]
    assert "logits differ" in caplog.text


@cuda
def test_graph_replay_still_rejects_nonfinite_logits():
    model = torch.nn.Identity()
    def run(batch):
        return infer_policy_wdl_batch(
            model, batch, torch.device("cuda"), observation_shape=(3,), policy_size=3,
            wdl_size=3, forward_key="toy", forward_policy_wdl_logits=lambda _, x: (x.sqrt(), x + 1),
            cuda_graph_rows=4,
        )

    assert not run(torch.ones(4, 3)).timing["cuda_graph_replayed"]
    assert run(torch.ones(4, 3)).timing["cuda_graph_replayed"]
    with pytest.raises(ValueError, match="invalid probabilities"):
        run(-torch.ones(4, 3))
