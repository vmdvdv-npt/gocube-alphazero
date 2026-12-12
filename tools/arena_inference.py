"""Shared parent-side Arena inference adapter.

Arena profiles provide only the model-specific forward boundary.  Tensor
transport, inference mode, normalization, validation, CPU return transport and
timing are owned here through ``BatchedPolicyWDLInferenceOwner``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Callable

import torch

from gocube_golden.inference import BatchedPolicyWDLInferenceOwner


@dataclass(frozen=True)
class ArenaInferenceBatch:
    policy: torch.Tensor
    wdl: torch.Tensor
    timing: dict[str, float]
    owner: BatchedPolicyWDLInferenceOwner


class _ArenaForward:
    """One immutable model and at most one fixed-size CUDA graph per owner."""

    def __init__(self, forward: Callable[[torch.Tensor], object], rows: int) -> None:
        self.forward = forward
        self.rows = rows
        self.graph = None
        self.replayed = False

    def _prepare(self, batch: torch.Tensor, expected: object) -> None:
        # The owner runs serially under inference_mode. Capture only logits.
        # Its validation and blocking CPU materialization still run every call.
        with torch.cuda.device(batch.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                static_input = torch.zeros_like(batch)
                for _ in range(3):
                    self.forward(static_input)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = self.forward(static_input)
            torch.cuda.current_stream().wait_stream(stream)

            # Replay on the actual input, distinct from the warmup buffer.
            static_input.copy_(batch)
            graph.replay()
            if not (isinstance(outputs, tuple) and isinstance(expected, tuple)
                    and len(outputs) == len(expected) == 2
                    and all(torch.equal(a, b) for a, b in zip(outputs, expected))):
                raise RuntimeError("CUDA graph logits differ from eager inference")
            self.static_input = static_input
            self.outputs = outputs
            self.graph = graph

    def __call__(self, batch: torch.Tensor) -> object:
        self.replayed = False
        if not self.rows or batch.shape[0] != self.rows:
            return self.forward(batch)
        if self.graph is None:
            expected = self.forward(batch)
            try:
                self._prepare(batch, expected)
            except RuntimeError as error:
                # Never retry a failed capture. Surface a broken CUDA context
                # instead of treating an asynchronous device error as fallback.
                torch.cuda.synchronize(batch.device)
                self.rows = 0
                logging.getLogger(__name__).warning("Arena CUDA graph disabled: %s", error)
            return expected

        self.static_input.copy_(batch)
        self.graph.replay()
        self.replayed = True
        return self.outputs


_OWNER_CACHE: dict[
    tuple[int, str, tuple[int, ...], int, int, str, int],
    tuple[BatchedPolicyWDLInferenceOwner, _ArenaForward],
] = {}


def _owner_for(
    model: torch.nn.Module,
    *,
    device: torch.device,
    observation_shape: tuple[int, ...],
    policy_size: int,
    wdl_size: int,
    forward_key: str,
    forward_policy_wdl_logits: Callable[[torch.nn.Module, torch.Tensor], object],
    cuda_graph_rows: int,
) -> tuple[BatchedPolicyWDLInferenceOwner, _ArenaForward]:
    key = (
        id(model),
        str(device),
        tuple(int(value) for value in observation_shape),
        int(policy_size),
        int(wdl_size),
        str(forward_key),
        cuda_graph_rows,
    )
    cached = _OWNER_CACHE.get(key)
    if cached is None:
        forward = _ArenaForward(
            lambda batch: forward_policy_wdl_logits(model, batch),
            cuda_graph_rows if device.type == "cuda" and torch.version.cuda else 0,
        )
        owner = BatchedPolicyWDLInferenceOwner(
            model,
            device=device,
            expected_observation_shape=tuple(int(value) for value in observation_shape),
            expected_policy_size=int(policy_size),
            wdl_size=int(wdl_size),
            forward_policy_wdl_logits=forward,
        )
        cached = _OWNER_CACHE[key] = (owner, forward)
    elif cached[0].model is not model:
        raise RuntimeError("Arena inference owner cache model identity collision")
    return cached


def infer_policy_wdl_batch(
    model: torch.nn.Module,
    cpu_batch: torch.Tensor,
    device: torch.device,
    *,
    observation_shape: tuple[int, ...],
    policy_size: int,
    wdl_size: int,
    forward_key: str,
    forward_policy_wdl_logits: Callable[[torch.nn.Module, torch.Tensor], object],
    cuda_graph_rows: int = 0,
) -> ArenaInferenceBatch:
    """Run one Arena batch through the canonical parent-side inference owner."""

    device = torch.device(device)
    owner, forward = _owner_for(
        model,
        device=device,
        observation_shape=observation_shape,
        policy_size=policy_size,
        wdl_size=wdl_size,
        forward_key=forward_key,
        cuda_graph_rows=cuda_graph_rows,
        forward_policy_wdl_logits=forward_policy_wdl_logits,
    )
    result = owner.evaluate_shared_batch(cpu_batch)

    h2d_started = result.h2d_started_at
    h2d_finished = result.h2d_finished_at
    forward_started = result.forward_started_at
    forward_finished = result.forward_finished_at
    timing = {
        "h2d_ms": max(0.0, float(h2d_finished) - float(h2d_started)) * 1000.0,
        "forward_ms": max(0.0, float(forward_finished) - float(forward_started)) * 1000.0,
        "d2h_ms": owner._last_d2h_ms,
        "cuda_graph_replayed": forward.replayed,
    }
    return ArenaInferenceBatch(policy=result.policy, wdl=result.wdl, timing=timing, owner=owner)


def clear_arena_inference_owner_cache() -> None:
    """Test-only cache reset; production owns at most the models in this process."""

    _OWNER_CACHE.clear()


__all__ = [
    "ArenaInferenceBatch",
    "clear_arena_inference_owner_cache",
    "infer_policy_wdl_batch",
]
