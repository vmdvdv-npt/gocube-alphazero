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
    owner.enable_cuda_graphs(baseline=True)
    assert owner._forward_policy_wdl_logits is callback


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("komi", [4.5, 5.5, 6.5])
def test_graph_matches_eager_across_shapes_and_repeated_inputs(komi):
    model = MultiValueGraphNet(hidden=128, blocks=16, board=replace(TORUS9, komi=komi))
    eager = owner_for(model, "cuda", model)
    cached = owner_for(model, "cuda", model)
    cached.enable_cuda_graphs(baseline=True)
    with ThreadPoolExecutor(max_workers=1) as dispatcher:
        for rows, calls in [(32, 32), (64, 32), (7, 1), (32, 1), (64, 1)]:
            batch = torch.randn(rows, *model.board.observation_shape)
            expected = eager.evaluate_shared_batch(batch)
            for _ in range(calls):
                actual = dispatcher.submit(cached.evaluate_shared_batch, batch).result()
            for head in ("policy", "wdl"):
                torch.testing.assert_close(getattr(actual, head), getattr(expected, head), rtol=0, atol=0)
        assert {key[2][0] for key in cached._forward_policy_wdl_logits.cache} == {32, 64}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_eight_slot_adapter_uses_cuda_graphs(tmp_path):
    from unittest.mock import patch
    from gocube_golden import golden2, torus9_adaptation
    from gocube_golden._inference_graph import CudaGraphForward as _GraphForward
    from gocube_golden.selfplay_engine import CooperativeSelfPlayResult

    model = MultiValueGraphNet(hidden=16, blocks=2, board=replace(TORUS9, komi=4.5))
    checkpoint = tmp_path / "synthetic.pt"
    torch.save(model.state_dict(), checkpoint)
    with patch.object(torus9_adaptation, "run_cooperative_selfplay",
                      return_value=CooperativeSelfPlayResult((), {})) as engine:
        torus9_adaptation.selfplay(
            model, checkpoint=checkpoint, run_id="engine-regression", seed=7,
            ids=[f"game-{i:03d}" for i in range(128)], device="cuda", workers=16,
            active_games_per_worker=8, referee=golden2.referee_contract(4.5))
    call = engine.call_args.kwargs
    config = call["engine_config"]
    assert config.workers == 16 and config.inference_batch_cap == 64
    assert config.active_games_per_worker == call["active_games_per_worker"] == 8
    owner = call["adapter"].owner
    assert isinstance(owner._forward_policy_wdl_logits, _GraphForward)
    batch = torch.randn(64, *model.board.observation_shape)
    for _ in range(32):
        owner.evaluate_shared_batch(batch)
    assert 64 in {key[2][0] for key in owner._forward_policy_wdl_logits.cache}
