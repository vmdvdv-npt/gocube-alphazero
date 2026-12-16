"""Shared parent-side policy/WDL inference owner.

Topology adapters validate their model identity before constructing this
component.  The owner then performs the common tensor transport, forward,
normalization, shape and finite-value checks exactly once.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import torch

from .selfplay_engine import SharedInferenceResult


def _extract_policy_wdl(value: object) -> tuple[Any, Any]:
    if isinstance(value, tuple) and len(value) == 2:
        return value[0], value[1]
    policy = getattr(value, "policy_logits", None)
    wdl = getattr(value, "wdl_logits", None)
    if policy is not None and wdl is not None:
        return policy, wdl
    raise ValueError("Policy/WDL forward callback must return a pair or logits object")


class BatchedPolicyWDLInferenceOwner:
    """One generic owner for the policy/WDL heads used during search."""

    def __init__(
        self,
        model: object,
        *,
        device: str | torch.device,
        expected_observation_shape: tuple[int, ...],
        expected_policy_size: int,
        wdl_size: int = 3,
        forward_policy_wdl_logits: Callable[[Any], object] | None = None,
        measure_device: bool = False,
    ) -> None:
        if not expected_observation_shape or any(int(value) <= 0 for value in expected_observation_shape):
            raise ValueError("Inference owner observation shape must be positive")
        if int(expected_policy_size) <= 0 or int(wdl_size) <= 0:
            raise ValueError("Inference owner output dimensions must be positive")
        self._last_d2h_ms = 0.0
        self.model = model
        self.device = torch.device(device)
        self.device_timing_ms: dict[str, float] = {}
        self._measure_device = measure_device and self.device.type == "cuda"
        self._events = None
        self.expected_observation_shape = tuple(int(value) for value in expected_observation_shape)
        self.expected_policy_size = int(expected_policy_size)
        self.wdl_size = int(wdl_size)
        self._forward_policy_wdl_logits = forward_policy_wdl_logits or self._default_forward
        if not callable(self._forward_policy_wdl_logits):
            raise ValueError("Inference owner forward callback must be callable")
        to = getattr(self.model, "to", None)
        if callable(to):
            to(self.device)
        eval_method = getattr(self.model, "eval", None)
        if callable(eval_method):
            eval_method()

    def _enable_selfplay_graphs(self):
        from ._selfplay_graph import _GraphForward
        if self.device.type == "cuda" and self._forward_policy_wdl_logits is self.model:
            self._forward_policy_wdl_logits = _GraphForward(self.model)

    def _default_forward(self, batch: Any) -> object:
        forward = getattr(self.model, "forward", None)
        if not callable(forward):
            raise ValueError("Inference owner model has no forward method")
        return forward(batch)

    def evaluate_shared_batch(self, observations: Any) -> SharedInferenceResult:
        """Return validated CPU heads backed by one batch materialization."""
        if not isinstance(observations, torch.Tensor):
            raise ValueError("Shared observations must be a torch.Tensor")
        if observations.ndim != len(self.expected_observation_shape) + 1:
            raise ValueError("Shared observations must include exactly one batch dimension")
        if tuple(observations.shape[1:]) != self.expected_observation_shape:
            raise ValueError(
                "Shared observation shape drift: "
                f"expected [batch,{','.join(str(value) for value in self.expected_observation_shape)}]"
            )
        if observations.dtype != torch.float32 or not bool(torch.isfinite(observations).all()):
            raise ValueError("Shared observations must be finite float32")
        rows = int(observations.shape[0])
        if rows <= 0:
            raise ValueError("Shared inference batch must be non-empty")

        if self._measure_device and self._events is None:
            self._events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(5))
        stream = torch.cuda.current_stream(self.device) if self._events else None
        if self._events:
            self._events[0].record(stream)
        h2d_started = time.perf_counter()
        device_observations = observations.to(self.device, non_blocking=self.device.type == "cuda")
        h2d_finished = time.perf_counter()
        if self._events:
            self._events[1].record(stream)
        forward_started = time.perf_counter()
        with torch.inference_mode():
            raw_policy, raw_wdl = _extract_policy_wdl(self._forward_policy_wdl_logits(device_observations))
            policies = torch.softmax(raw_policy, dim=1)
            wdls = torch.softmax(raw_wdl, dim=1)
        if self._events:
            self._events[2].record(stream)
        forward_finished = time.perf_counter()

        if tuple(policies.shape) != (rows, self.expected_policy_size):
            raise ValueError("Central policy head shape drift")
        if tuple(wdls.shape) != (rows, self.wdl_size):
            raise ValueError("Central WDL head shape drift")
        outputs = torch.cat((policies, wdls), dim=1)
        # One blocking transfer covers both heads. Validate the exact values
        # consumed by workers without scalar CUDA reads or Python lists.
        transfer_started = time.perf_counter()
        if self._events:
            # One transfer to independent CPU storage; synchronization
            # replaces the blocking copy, not an additional forward barrier.
            host = torch.empty_like(outputs, device="cpu", pin_memory=True)
            self._events[3].record(stream)
            host.copy_(outputs.detach(), non_blocking=True)
            self._events[4].record(stream)
            self._events[4].synchronize()
            outputs = host
            self.device_timing_ms.update(
                h2d_device_ms=self._events[0].elapsed_time(self._events[1]),
                forward_device_ms=self._events[1].elapsed_time(self._events[2]),
                d2h_device_ms=self._events[3].elapsed_time(self._events[4]),
            )
        else:
            outputs = outputs.detach().to("cpu")
        self._last_d2h_ms = (time.perf_counter() - transfer_started) * 1000.0
        if not bool(torch.isfinite(outputs).all()) or bool((outputs < 0.0).any()):
            raise ValueError("Central inference produced invalid probabilities")
        return SharedInferenceResult(
            policy=outputs[:, :self.expected_policy_size],
            wdl=outputs[:, self.expected_policy_size:],
            h2d_started_at=h2d_started,
            h2d_finished_at=h2d_finished,
            forward_started_at=forward_started,
            forward_finished_at=forward_finished,
        )


__all__ = ["BatchedPolicyWDLInferenceOwner"]
