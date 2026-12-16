"""Exact-shape CUDA Graph backend shared by all neural inference owners."""
from dataclasses import dataclass
import logging

import torch

GRAPH_ROWS = (64, 96)


@dataclass
class _Captured:
    graph: torch.cuda.CUDAGraph
    static_input: torch.Tensor
    outputs: tuple[torch.Tensor, torch.Tensor]

    def replay(self, batch):
        self.static_input.copy_(batch)
        self.graph.replay()
        return self.outputs


class CudaGraphForward:
    """No padding, extra waits or replay across an actor revision."""

    def __init__(self, forward, *, enabled=True, supported=True, rows=GRAPH_ROWS, min_hits=1,
                 max_graphs=None, revision=None, min_free_bytes=0):
        self.forward = forward
        self.enabled = enabled
        self.supported = supported
        self.cache: dict[tuple, _Captured | str] = {}
        self.outcome = "disabled"
        self.rows = frozenset(rows)
        self.min_hits = min_hits
        self.max_graphs = len(self.rows) if max_graphs is None else max_graphs
        self.min_free_bytes = min_free_bytes
        self.revision = revision
        self.current_revision = None
        self.seen = {}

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
                with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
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
        elif batch.shape[0] not in self.rows:
            self.outcome = "batch_not_64_or_96"
        else:
            key = (batch.device, batch.dtype, tuple(batch.shape), tuple(batch.stride()),
                   torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision(),
                   torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic,
                   torch.backends.cudnn.benchmark, torch.are_deterministic_algorithms_enabled())
            if torch.is_autocast_enabled():
                self.outcome = "autocast"
                return self.forward(batch)
            if self.revision is not None:
                revision = self.revision()
                if revision is None:
                    self.cache.clear()
                    self.seen.clear()
                    self.current_revision = None
                    self.outcome = "untracked_model_revision"
                    return self.forward(batch)
                if revision != self.current_revision:
                    self.cache.clear()
                    self.seen.clear()
                    self.current_revision = revision
            cached = self.cache.get(key)
            if isinstance(cached, _Captured):
                self.outcome = "replay"
                return cached.replay(batch)
            if isinstance(cached, str):
                self.outcome = cached
                return self.forward(batch)

            expected = self.forward(batch)
            if len(self.cache) >= self.max_graphs:
                # Noncanonical stride, precision or dtype cannot leave an
                # unbounded number of graph-private allocator pools alive.
                self.outcome = "graph_cache_capacity"
                return expected
            hits = min(self.min_hits, self.seen.get(key, 0) + 1)
            # Noncanonical keys cannot grow an unbounded history either.
            if key in self.seen or len(self.seen) < 2 * self.max_graphs:
                self.seen[key] = hits
            if hits < self.min_hits:
                self.outcome = "warmup"
                return expected
            if self.min_free_bytes and torch.cuda.mem_get_info(batch.device)[0] < self.min_free_bytes:
                self.outcome = "insufficient_vram_headroom"
                self.seen.pop(key, None)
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
                logging.getLogger(__name__).warning("CUDA capture unsupported: %s", error)
                return expected
            actual = graph.replay(batch)
            if not (isinstance(actual, tuple) and isinstance(expected, tuple)
                    and len(actual) == len(expected) == 2
                    and all(torch.equal(a, b) for a, b in zip(actual, expected))):
                self.cache[key] = self.outcome = "eager_logits_mismatch"
                logging.getLogger(__name__).warning("CUDA graph logits differ from eager inference (%s)", batch.shape)
            else:
                self.cache[key] = graph
                self.outcome = "validated_capture"
            return expected
        return self.forward(batch)


def model_revision(model):
    """Captured parameter/buffer storage and mutable forward state.

    Held immutable by the driver during a game. Include version counters as
    well as storage/metadata so replacement, in-place mutation, device moves
    and BoardSpec/view changes invalidate a cached graph.
    """
    tensors = (*model.parameters(), *model.buffers())
    # Inference tensors deliberately omit version counters. Conservatively
    # refuse to capture rather than miss an in-place mutable update.
    if any(t.is_inference() for t in tensors):
        return None
    signature = tuple((id(t), t.data_ptr(), t._version, t.device, t.dtype,
                       tuple(t.shape), tuple(t.stride())) for t in tensors)
    return (model.training, getattr(model, "architecture_id", None), getattr(model, "board", None), signature)
