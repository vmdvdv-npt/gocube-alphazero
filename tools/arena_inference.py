"""Shared parent-side Arena inference adapter (one serial inference owner)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch

from gocube_golden.inference import BatchedPolicyWDLInferenceOwner, _extract_policy_wdl
from gocube_golden._inference_graph import CudaGraphForward as _ArenaForward, model_revision


@dataclass(frozen=True)
class ArenaInferenceBatch:
    policy: torch.Tensor
    wdl: torch.Tensor
    timing: dict[str, object]
    owner: BatchedPolicyWDLInferenceOwner


_OWNER_CACHE = OrderedDict()
_OWNER_CACHE_LIMIT = 4


def _owner_for(model, *, device, observation_shape, policy_size, wdl_size, forward_key,
               forward_policy_wdl_logits, cuda_graphs, capture_supported, measure_device):
    # Arena loads immutable checkpoints before the broker starts. BoardSpec
    # is frozen, and both the model's board and the caller's scoring/forward
    # configuration form part of the owner identity. A new device or BoardSpec
    # can never replay a graph of its predecessor.
    key = (id(model), device, observation_shape, policy_size, wdl_size, forward_key,
           getattr(model, "board", None), getattr(model, "architecture_id", None),
           model.training, cuda_graphs, capture_supported, measure_device)
    if key not in _OWNER_CACHE:
        # Drop stale captures of the same mutable Python instance, including
        # their model-device pointers, before moving/reconfiguring the owner.
        for old in tuple(_OWNER_CACHE):
            if old[0] == id(model):
                del _OWNER_CACHE[old]
        if len(_OWNER_CACHE) >= _OWNER_CACHE_LIMIT:
            _OWNER_CACHE.popitem(last=False)
        forward = _ArenaForward(lambda batch: _extract_policy_wdl(forward_policy_wdl_logits(model, batch)),
                                enabled=cuda_graphs, supported=capture_supported,
                                revision=lambda: model_revision(model))
        owner = BatchedPolicyWDLInferenceOwner(
            model, device=device, expected_observation_shape=observation_shape,
            expected_policy_size=policy_size, wdl_size=wdl_size,
            forward_policy_wdl_logits=forward, measure_device=measure_device,
        )
        _OWNER_CACHE[key] = (owner, forward)
    _OWNER_CACHE.move_to_end(key)
    return _OWNER_CACHE[key]


def _inference_owner(model, device, *, observation_shape, policy_size, wdl_size, forward_key,
                     forward_policy_wdl_logits, cuda_graphs=False, capture_supported=True, measure_device=False):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _owner_for(
        model, device=device, observation_shape=tuple(observation_shape), policy_size=policy_size,
        wdl_size=wdl_size, forward_key=forward_key, cuda_graphs=cuda_graphs,
        capture_supported=capture_supported, measure_device=measure_device,
        forward_policy_wdl_logits=forward_policy_wdl_logits,
    )


def transfer_policy_wdl_batch(model, cpu_batch, device, **options):
    owner, _ = _inference_owner(model, device, **options)
    return owner.transfer_ahead(cpu_batch)


def infer_policy_wdl_batch(model, cpu_batch, device, **options) -> ArenaInferenceBatch:
    """Return validated CPU heads. Only graph-eligible shapes capture logits."""
    owner, forward = _inference_owner(model, device, **options)
    result = owner.evaluate_shared_batch(cpu_batch)
    timing = dict(
        h2d_ms=(result.h2d_finished_at - result.h2d_started_at) * 1000.0,
        forward_ms=(result.forward_finished_at - result.forward_started_at) * 1000.0,
        d2h_ms=owner._last_d2h_ms,
        cuda_graph_replayed=forward.outcome == "replay",
        cuda_graph_outcome=forward.outcome,
        **owner.device_timing_ms,
    )
    return ArenaInferenceBatch(policy=result.policy, wdl=result.wdl, timing=timing, owner=owner)


def clear_arena_inference_owner_cache() -> None:
    _OWNER_CACHE.clear()


__all__ = ["ArenaInferenceBatch", "clear_arena_inference_owner_cache", "infer_policy_wdl_batch"]
