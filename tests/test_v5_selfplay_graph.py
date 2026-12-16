from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch

from gocube_golden.inference import BatchedPolicyWDLInferenceOwner
from gocube_golden.torus9_m137_5ch import MultiValueGraphNet, TORUS9


def owner_for(model, device, forward):
    return BatchedPolicyWDLInferenceOwner(
        model, device=device, expected_observation_shape=model.board.observation_shape,
        expected_policy_size=82, forward_policy_wdl_logits=forward)


def test_cpu_forward_is_preserved():
    model = MultiValueGraphNet(hidden=16, blocks=2, board=TORUS9)
    callback = model
    owner = owner_for(model, "cpu", callback)
    owner._enable_selfplay_graphs()
    assert owner._forward_policy_wdl_logits is callback


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("komi", [4.5, 5.5, 6.5])
def test_graph_matches_eager_across_shapes_and_repeated_inputs(komi):
    model = MultiValueGraphNet(hidden=128, blocks=16, board=replace(TORUS9, komi=komi))
    eager = owner_for(model, "cuda", model)
    cached = owner_for(model, "cuda", model)
    cached._enable_selfplay_graphs()
    with ThreadPoolExecutor(max_workers=1) as dispatcher:
        for rows, calls in [(32, 32), (64, 32), (7, 1), (32, 1), (64, 1)]:
            batch = torch.randn(rows, *model.board.observation_shape)
            expected = eager.evaluate_shared_batch(batch)
            for _ in range(calls):
                actual = dispatcher.submit(cached.evaluate_shared_batch, batch).result()
            for head in ("policy", "wdl"):
                torch.testing.assert_close(getattr(actual, head), getattr(expected, head), rtol=0, atol=0)
        assert set(cached._forward_policy_wdl_logits.graphs) == {32, 64}
