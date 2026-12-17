"""Topology-neutral FIFO/coalescing and one-batch bounded preparation."""
from __future__ import annotations
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import threading
from typing import Any, Hashable, Sequence

@dataclass
class PendingInferenceQueue:
    """Pending inference requests for one model hash."""

    requests: deque[object] = field(default_factory=deque)
    rows: int = 0
    first_broker_received_at: float | None = None

    @staticmethod
    def _broker_received_at(request) -> float:
        """Return the broker timestamp without rewriting worker provenance.

        ``enqueued_at`` is accepted only as a compatibility fallback for
        scheduler unit tests and older in-process callers.  Production
        requests always carry the explicit ``broker_received_at`` field.
        """
        value = (request.get("broker_received_at", request.get("enqueued_at"))
                 if isinstance(request, Mapping) else request.broker_received_at)
        if value is None:
            raise ValueError("Arena inference request has no broker receive timestamp")
        return float(value)

    @staticmethod
    def request_rows(request):
        return int(request["rows"] if isinstance(request, Mapping) else request.rows)

    def append(self, request) -> None:
        request_rows = self.request_rows(request)
        if request_rows <= 0:
            raise ValueError("Arena inference request rows must be positive")
        if not self.requests:
            self.first_broker_received_at = self._broker_received_at(request)
        self.requests.append(request)
        self.rows += request_rows

    def ready(self, *, cap: int, deadline: float, now: float) -> bool:
        return bool(self.requests) and (self.rows >= cap or now >= deadline)

    def pop_batch(self, cap: int) -> tuple[list, float]:
        if not self.requests:
            raise RuntimeError("Cannot dispatch an empty model-aware inference queue")
        first_broker_received_at = self.first_broker_received_at
        if first_broker_received_at is None:
            raise RuntimeError(
                "Model-aware inference queue lost its first broker receive time"
            )
        batch = []
        batch_rows = 0
        while self.requests:
            request = self.requests[0]
            request_rows = self.request_rows(request)
            if batch and batch_rows + request_rows > cap:
                break
            if request_rows > cap:
                raise RuntimeError(
                    "Arena inference request exceeds the configured batch cap"
                )
            batch.append(self.requests.popleft())
            batch_rows += request_rows
            self.rows -= request_rows
            if batch_rows == cap:
                break
        if self.requests:
            self.first_broker_received_at = self._broker_received_at(self.requests[0])
        else:
            self.first_broker_received_at = None
        return batch, first_broker_received_at


class CompatibleBatchScheduler:
    """Fair row-capped coalescing queues keyed by model hash.

    Each model gets its own cap and deadline.  Ready models are dispatched in
    round-robin order, so a continuously busy model cannot starve another
    model whose independent deadline has expired.
    """

    def __init__(self, model_hashes: Sequence[Hashable], *, cap: int, wait_ms: float, max_pending_rows=None) -> None:
        if not model_hashes or len(set(model_hashes)) != len(model_hashes):
            raise ValueError("Model-aware scheduler requires distinct model hashes")
        if cap <= 0 or wait_ms < 0.0 or not math.isfinite(float(wait_ms)):
            raise ValueError("Model-aware scheduler cap/wait is invalid")
        self.cap = int(cap)
        self.wait_seconds = float(wait_ms) / 1000.0
        self.model_hashes = tuple(model_hashes)
        self.max_pending_rows = max_pending_rows
        self.queues = {model_hash: PendingInferenceQueue() for model_hash in self.model_hashes}
        self._next_ready_index = 0
        self._condition = threading.Condition()
        self._prefetch_owner_busy = False

    @property
    def condition(self) -> Any:
        """Condition shared by the broker ingress and dispatch loop."""
        return self._condition

    def enqueue(self, request, *, model_key=None) -> None:
        with self._condition:
            model_hash = request["model_hash"] if model_key is None else model_key
            if model_hash not in self.queues:
                raise RuntimeError(
                    f"Inference request references unknown model hash {model_hash}"
                )
            if self.max_pending_rows is not None and (
                    self.pending_rows() + PendingInferenceQueue.request_rows(request) > self.max_pending_rows):
                raise RuntimeError("Inference exceeded active slot admission bound")
            self.queues[model_hash].append(request)
            self._condition.notify_all()

    def pending_rows(self) -> int:
        with self._condition:
            return sum(queue.rows for queue in self.queues.values())

    def pending_rows_by_model(self) -> dict[str, int]:
        with self._condition:
            return {model_hash: queue.rows for model_hash, queue in self.queues.items()}

    def set_prefetch_owner_busy(self, busy: bool) -> None:
        """Set under the same condition as taking a prepared slot."""
        with self._condition:
            self._prefetch_owner_busy = busy
            self._condition.notify_all()

    def next_deadline(self, *, prefetch: bool = False) -> float | None:
        with self._condition:
            if prefetch and self._prefetch_owner_busy:
                # A partial batch can progress only through more ingress or
                # the owner becoming available. Reusing an expired timer
                # here would spin while the device is already busy.
                return None
            deadlines = [
                queue.first_broker_received_at + self.wait_seconds
                for queue in self.queues.values()
                if queue.first_broker_received_at is not None
            ]
            return min(deadlines) if deadlines else None

    def next_ready_model(self, now: float, *, prefetch: bool = False) -> Hashable | None:
        with self._condition:
            for offset in range(len(self.model_hashes)):
                index = (self._next_ready_index + offset) % len(self.model_hashes)
                model_hash = self.model_hashes[index]
                queue = self.queues[model_hash]
                deadline = queue.first_broker_received_at + self.wait_seconds if queue.first_broker_received_at is not None else float("inf")
                if queue.ready(cap=self.cap, deadline=deadline, now=now):
                    if prefetch and self._prefetch_owner_busy and queue.rows < self.cap:
                        # Keep a due partial queued so incoming requests can
                        # still fill it. Do not skip this model or advance the
                        # cursor: it is entitled to the next turn, even when
                        # another model already has a full batch.
                        return None
                    self._next_ready_index = (index + 1) % len(self.model_hashes)
                    return model_hash
            return None

    def pop_batch(self, model_hash: Hashable) -> tuple[list[Mapping[str, object]], float]:
        with self._condition:
            return self.queues[model_hash].pop_batch(self.cap)




class BatchPrefetch:
    """At most one prepared batch ahead of the synchronous compute owner.

    A producer may fill the next slot while the caller owns the current
    input/output. Source must wake and return None on cancellation. Tickets
    stay owned by the caller until that batch's delivery completes.
    """

    def __init__(self, take, prepare, *, wake, name, discard=lambda item: None):
        from queue import Queue

        self.stop_requested = threading.Event()
        self._slot = Queue(maxsize=1)
        self._credit = threading.Semaphore(1)
        self._take = take
        self._prepare = prepare
        self._wake = wake
        self._discard = discard
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)

    def start(self):
        self._thread.start()

    def _run(self):
        while not self.stop_requested.is_set():
            if not self._credit.acquire(timeout=.1):
                continue
            if self.stop_requested.is_set():
                return
            try:
                item = self._take()
                prepared = None if item is None else self._prepare(item)
                error = None
            except BaseException as exc:
                prepared, error = None, exc
            self._slot.put_nowait((prepared, error))
            self._wake()
            if prepared is None:
                break

    def pop(self, timeout=None):
        result, error = self._slot.get(timeout=timeout)
        self._credit.release()
        if error is not None:
            raise RuntimeError("Inference batch preparation failed") from error
        return result

    def close(self):
        self.stop_requested.set()
        self._wake()
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            raise RuntimeError("Inference batch preparation did not shut down")
        from queue import Empty
        try:
            prepared, _ = self._slot.get_nowait()
        except Empty:
            pass
        else:
            if prepared is not None:
                self._discard(prepared)


def validate_execution_resources(execution):
    """Resource limits independent of routing, observation shape and game rules."""
    validate_inference_profile(execution)
    for key in ("prefetch_batches", "prefetch_h2d", "overlap_delivery", "cuda_graphs", "inference_device_timing", "continuous_selfplay_queue"):
        if key in execution and type(execution[key]) is not bool:
            raise ValueError(f"execution.{key} must be boolean")
    for key, limit in (("active_games_per_worker", 1024), ("total_active_contexts", 1024),
                       ("inference_batch_cap", 512)):
        if key in execution and (type(execution[key]) is not int or not 1 <= execution[key] <= limit):
            raise ValueError(f"execution.{key} must be a positive integer at most {limit}")
    wait = execution.get("inference_batch_wait_ms", 1.0)
    if type(wait) not in (float, int) or not math.isfinite(wait) or wait < 0:
        raise ValueError("execution.inference_batch_wait_ms must be finite and nonnegative")
    if execution.get("prefetch_h2d") and not execution.get("prefetch_batches"):
        raise ValueError("prefetch_h2d requires prefetch_batches")
    cap = execution.get("inference_batch_cap", 64)
    slots = execution.get("active_games_per_worker", 8)
    total = execution.get("total_active_contexts", slots * execution["workers"])
    if total > slots * execution["workers"] or min(slots, total) > cap:
        raise ValueError("Inference shared ticket width or total context cap is incompatible with execution")


class FairDeviceLane:
    """Serialize ready owners on one CUDA device, in admission order."""

    def __init__(self):
        self.condition = threading.Condition()
        self.waiters = deque()

    def __enter__(self):
        token = object()
        with self.condition:
            self.waiters.append(token)
            try:
                self.condition.wait_for(lambda: self.waiters[0] is token)
            except BaseException:
                self.waiters.remove(token)
                self.condition.notify_all()
                raise
        return self

    def __exit__(self, *exc):
        with self.condition:
            self.waiters.popleft()
            self.condition.notify_all()


_device_lanes = {}
_device_lanes_lock = threading.Lock()


def fair_device_lane(device):
    with _device_lanes_lock:
        return _device_lanes.setdefault(device, FairDeviceLane())


INFERENCE_FLAGS = ("prefetch_batches", "prefetch_h2d", "overlap_delivery",
                   "cuda_graphs", "continuous_selfplay_queue")


def validate_inference_profile(settings):
    profile = settings.get("inference_profile", "auto")
    if profile not in ("auto", "baseline"):
        raise ValueError("inference_profile must be auto or baseline")
    if profile == "baseline" and any(settings.get(flag) for flag in INFERENCE_FLAGS):
        raise ValueError("baseline cannot enable experimental inference flags")
    return profile


def inference_selection(settings, *, mode, contexts=None, batch_cap=None,
                        continuous=False, observed_graph=None):
    """Settings and evidence summaries; no probing or device work on startup."""
    profile = validate_inference_profile(settings)
    start_flags = {}
    for flag in INFERENCE_FLAGS:
        value = settings.get(flag)
        if flag == "continuous_selfplay_queue" and continuous:
            status, reason = "ON", "resolved_collection_queue"
        elif flag == "overlap_delivery" and mode == "arena":
            status, reason = "ON", "existing_arena_delivery"
        elif flag == "cuda_graphs" and value is True:
            status, reason = "AUTO", "try_compatible_exact_shapes"
        elif flag == "cuda_graphs" and value is None and profile == "auto" and mode != "arena":
            status, reason = "LEGACY IF ELIGIBLE", "pinned_baseline_policy_until_a_b"
        else:
            status = "ON" if value else "OFF"
            reason = "operator_override" if value is not None else (
                "baseline" if profile == "baseline" else "not_yet_qualified")
        start_flags[flag] = {"requested": value, "resolved": status, "reason": reason}
    result = dict(engine="Universal", profile=profile.upper(), flags=start_flags,
                  active_contexts=contexts, gpu_batch_cap=batch_cap)
    if observed_graph is not None:
        result["graph_outcomes"] = observed_graph
    return result


def graph_facts(outcomes):
    from collections import Counter
    combined = Counter()
    for counts in outcomes:
        for key, value in counts.items():
            combined[key] += int(value)
    total = sum(combined.values())
    replays = combined.pop("replay", 0)
    return {"graph_batches": replays, "eager_batches": total - replays, "total_batches": total,
            "eager_reasons": dict(combined)}


def inference_lines(selection):
    if not selection:
        return []
    flags = selection.get("flags", {})
    labels = (("prefetch_batches", "CPU prefetch"), ("prefetch_h2d", "Async H2D"),
              ("overlap_delivery", "Delivery overlap"), ("cuda_graphs", "CUDA Graph"),
              ("continuous_selfplay_queue", "Continuous queue"))
    setting = " · ".join(f"{label}: {flags.get(key, {}).get('resolved', '?')}" for key, label in labels)
    lines = [f"Inference: {selection['engine']} · {selection['profile']}", setting]
    if selection.get("active_contexts") is not None:
        lines.append(f"Active contexts: {selection['active_contexts']} · GPU batch cap: {selection['gpu_batch_cap']}")
    facts = selection.get("graph_outcomes") or {}
    if facts.get("total_batches"):
        graph, eager = facts["graph_batches"], facts["eager_batches"]
        lines.append(f"Graph used: {graph}/{graph + eager} · Eager: {eager}")
        if facts["eager_reasons"]:
            lines.append("Eager reasons: " + ", ".join(f"{key}={n}" for key, n in sorted(facts["eager_reasons"].items())))
    return lines
