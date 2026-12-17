"""Shared parent-side policy/WDL inference owner.

Topology adapters validate their model identity before constructing this
component.  The owner then performs the common tensor transport, forward,
normalization, shape and finite-value checks exactly once.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
import threading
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


@dataclass
class PreparedObservations:
    owner: object
    source: torch.Tensor
    tensor: torch.Tensor
    copied: object
    copy_start_event: object
    submit_started: float
    submit_finished: float
    slot: int
    released: bool = False

    @property
    def shape(self):
        return self.tensor.shape

    def release(self):
        if not self.released:
            self.owner._release_copy_slot(self.slot)
            self.released = True

    def wait_copy(self):
        if not self.released:
            self.copied.synchronize()
            self.release()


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
        self._copy_stream = None
        self._copy_slots = [None, None]
        self._copy_leases = set()
        self._copy_lock = threading.Lock()
        self._device_lane = None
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

    def use_fair_device_lane(self):
        if self.device.type == "cuda":
            from .inference_queue import fair_device_lane
            device_index = self.device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
            self._device_lane = fair_device_lane(device_index)

    def enable_cuda_graphs(self, *, baseline=False):
        from ._inference_graph import CudaGraphForward, GRAPH_ROWS, model_revision
        if self.device.type == "cuda":
            # The old exact-shape policy remains available only to reproduce
            # the production baseline on its original workload.
            rows = tuple(range(4, 65, 4)) if baseline else GRAPH_ROWS
            forward = self._forward_policy_wdl_logits
            self._forward_policy_wdl_logits = CudaGraphForward(
                lambda inputs: _extract_policy_wdl(forward(inputs)),
                rows=rows, min_hits=32 if baseline else 2,
                min_free_bytes=1024**3 if baseline else 512 * 2**20,
                revision=lambda: model_revision(self.model))

    def _default_forward(self, batch: Any) -> object:
        forward = getattr(self.model, "forward", None)
        if not callable(forward):
            raise ValueError("Inference owner model has no forward method")
        return forward(batch)

    def _validate(self, observations):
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

    def _release_copy_slot(self, slot):
        with self._copy_lock:
            self._copy_leases.remove(slot)

    def transfer_ahead(self, observations):
        """Queue H2D on a dedicated stream, retaining both leased slots."""
        if self.device.type != "cuda":
            return observations
        self._validate(observations)
        with self._copy_lock:
            slot = next((key for key in range(len(self._copy_slots)) if key not in self._copy_leases), None)
            if slot is None:
                raise RuntimeError("CUDA transfer exceeded two-slot admission bound")
            self._copy_leases.add(slot)
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=self.device)
        rows = len(observations)
        saved = self._copy_slots[slot]
        host_buffer, device_buffer = saved if saved is not None else (None, None)
        if observations.is_pinned():
            host = observations
        else:
            if host_buffer is None or len(host_buffer) < rows:
                host_buffer = torch.empty_like(observations, device="cpu", pin_memory=True)
            host = host_buffer[:rows]
            host.copy_(observations)
        begin = torch.cuda.Event(enable_timing=True) if self._measure_device else None
        end = torch.cuda.Event(enable_timing=self._measure_device)
        started = time.perf_counter()
        with torch.cuda.stream(self._copy_stream):
            if device_buffer is None or len(device_buffer) < rows:
                device_buffer = torch.empty_like(observations, device=self.device)
            tensor = device_buffer[:rows]
            if begin is not None:
                begin.record(self._copy_stream)
            tensor.copy_(host, non_blocking=True)
            end.record(self._copy_stream)
        self._copy_slots[slot] = (host_buffer, device_buffer)
        return PreparedObservations(self, host, tensor, end, begin, started, time.perf_counter(), slot)

    def evaluate_shared_batch(self, observations: Any) -> SharedInferenceResult:
        """Consume one batch on the serial compute stream and return independent CPU heads."""
        try:
            if self._device_lane is not None:
                with self._device_lane:
                    result = self._evaluate(observations)
            else:
                result = self._evaluate(observations)
        except BaseException:
            if isinstance(observations, PreparedObservations) and observations.owner is self:
                observations.wait_copy()
            raise
        if isinstance(observations, PreparedObservations):
            # Blocking CPU return already fences the copy and all GPU reads.
            observations.release()
        return result

    def _evaluate(self, observations):
        prepared = observations if isinstance(observations, PreparedObservations) else None
        if prepared is not None:
            if prepared.owner is not self or prepared.released:
                raise ValueError("Prepared observations are stale or belong to another inference owner")
        else:
            self._validate(observations)
        rows = int(observations.shape[0])

        if self._measure_device and self._events is None:
            self._events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(5))
        stream = torch.cuda.current_stream(self.device) if self._events or prepared else None
        if prepared is not None:
            stream.wait_event(prepared.copied)
            device_observations = prepared.tensor
            device_observations.record_stream(stream)
            h2d_started, h2d_finished = prepared.submit_started, prepared.submit_finished
        else:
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
                h2d_device_ms=(prepared.copy_start_event.elapsed_time(prepared.copied) if prepared is not None
                               else self._events[0].elapsed_time(self._events[1])),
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
