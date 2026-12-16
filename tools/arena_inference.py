"""Shared parent-side Arena inference adapter (one serial inference owner)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
from typing import Callable, Hashable

import torch

from gocube_golden.inference import BatchedPolicyWDLInferenceOwner


GRAPH_ROWS = (64, 96)


@dataclass(frozen=True)
class ArenaInferenceBatch:
    policy: torch.Tensor
    wdl: torch.Tensor
    timing: dict[str, object]
    owner: BatchedPolicyWDLInferenceOwner


@dataclass
class _Captured:
    graph: torch.cuda.CUDAGraph
    static_input: torch.Tensor
    outputs: tuple[torch.Tensor, torch.Tensor]

    def replay(self, batch):
        self.static_input.copy_(batch)
        self.graph.replay()
        return self.outputs


class _ArenaForward:
    """No padded rows or waits. Each owner can retain only two exact shapes."""

    def __init__(self, forward, *, enabled, supported):
        self.forward = forward
        self.enabled = enabled
        self.supported = supported
        self.cache: dict[tuple, _Captured | str] = {}
        self.outcome = "disabled"

    def _prepare(self, batch):
        # GPU inputs/static outputs stay alive for as long as the graph.
        with torch.cuda.device(batch.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                static_input = torch.empty_like(batch)
                static_input.copy_(batch)
                for _ in range(3):
                    self.forward(static_input)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = self.forward(static_input)
            torch.cuda.current_stream().wait_stream(stream)
        return _Captured(graph, static_input, outputs)

    def __call__(self, batch):
        if not self.enabled:
            self.outcome = "disabled"
        elif not self.supported:
            self.outcome = "unsupported_forward"
        elif batch.device.type != "cuda" or not torch.version.cuda:
            self.outcome = "unsupported_device"
        elif batch.shape[0] not in GRAPH_ROWS:
            self.outcome = "batch_not_64_or_96"
        else:
            key = (batch.device, batch.dtype, tuple(batch.shape), tuple(batch.stride()),
                   torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision(),
                   torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic,
                   torch.backends.cudnn.benchmark, torch.are_deterministic_algorithms_enabled())
            if torch.is_autocast_enabled():
                self.outcome = "autocast"
                return self.forward(batch)
            cached = self.cache.get(key)
            if isinstance(cached, _Captured):
                self.outcome = "replay"
                return cached.replay(batch)
            if isinstance(cached, str):
                self.outcome = cached
                return self.forward(batch)

            expected = self.forward(batch)
            if len(self.cache) >= len(GRAPH_ROWS):
                # Noncanonical stride, precision or dtype cannot leave an
                # unbounded number of graph-private allocator pools alive.
                self.outcome = "graph_cache_capacity"
                return expected
            try:
                graph = self._prepare(batch)
            except RuntimeError as error:
                # Only known unsupported capture operations get eager
                # fallback. OOM, illegal memory/device, and replay errors
                # are real execution failures and propagate.
                if not any(reason in str(error).lower() for reason in (
                    "operation not permitted when stream is capturing",
                    "operation is not permitted when stream is capturing",
                    "cudaerrorstreamcaptureunsupported",
                )):
                    raise
                torch.cuda.synchronize(batch.device)
                self.cache[key] = self.outcome = "capture_unsupported"
                logging.getLogger(__name__).warning("Arena CUDA capture unsupported: %s", error)
                return expected
            actual = graph.replay(batch)
            if not (isinstance(actual, tuple) and isinstance(expected, tuple)
                    and len(actual) == len(expected) == 2
                    and all(torch.equal(a, b) for a, b in zip(actual, expected))):
                self.cache[key] = self.outcome = "eager_logits_mismatch"
                logging.getLogger(__name__).warning("Arena CUDA graph logits differ from eager inference (%s)", batch.shape)
            else:
                self.cache[key] = graph
                self.outcome = "validated_capture"
            return expected
        return self.forward(batch)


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
        forward = _ArenaForward(lambda batch: forward_policy_wdl_logits(model, batch),
                                enabled=cuda_graphs, supported=capture_supported)
        owner = BatchedPolicyWDLInferenceOwner(
            model, device=device, expected_observation_shape=observation_shape,
            expected_policy_size=policy_size, wdl_size=wdl_size,
            forward_policy_wdl_logits=forward, measure_device=measure_device,
        )
        _OWNER_CACHE[key] = (owner, forward)
    _OWNER_CACHE.move_to_end(key)
    return _OWNER_CACHE[key]


def infer_policy_wdl_batch(
    model: torch.nn.Module,
    cpu_batch: torch.Tensor,
    device: torch.device,
    *,
    observation_shape: tuple[int, ...],
    policy_size: int,
    wdl_size: int,
    forward_key: Hashable,
    forward_policy_wdl_logits: Callable[[torch.nn.Module, torch.Tensor], object],
    cuda_graphs: bool = False,
    capture_supported: bool = True,
    measure_device: bool = False,
) -> ArenaInferenceBatch:
    """Return validated CPU heads. Only graph-eligible shapes capture logits."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    owner, forward = _owner_for(
        model, device=device, observation_shape=tuple(observation_shape), policy_size=policy_size,
        wdl_size=wdl_size, forward_key=forward_key, cuda_graphs=cuda_graphs,
        capture_supported=capture_supported, measure_device=measure_device,
        forward_policy_wdl_logits=forward_policy_wdl_logits,
    )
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
