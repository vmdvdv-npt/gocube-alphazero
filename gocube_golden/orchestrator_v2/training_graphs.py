"""Bounded training-only CUDA graphs. Adam and all integrity gates stay eager."""
import logging

import torch

from ..torus9_m137_5ch import MultiValueGraphNet


def _matches(expected, actual, params):
    """One-time parity gate. Leave .grad untouched for the actual update."""
    if any(tuple(a) != tuple(b) for a, b in zip(expected, actual)):
        return False
    for left, right in zip(expected, actual):
        if not torch.equal(torch.stack(list(left.values())).view(torch.uint8),
                           torch.stack(list(right.values())).view(torch.uint8)):
            return False
    if not params:
        return True
    loss = sum(expected[0].values())
    if not torch.isfinite(loss):
        return False
    left = torch.autograd.grad(loss, params)
    right = torch.autograd.grad(sum(actual[0].values()), params)
    return torch.equal(torch.cat([g.flatten() for g in left]).view(torch.uint8),
                       torch.cat([g.flatten() for g in right]).view(torch.uint8))


class TrainingGraphs:
    def __init__(self):
        self.entries = {}
        self.replays = 0
        self.skips = 0

    def losses(self, model, batch, eager, *, validation=False):
        args = tuple(batch.values())
        params = tuple(model.parameters())
        if (type(model) is not MultiValueGraphNet or model.training == validation
                or torch.is_grad_enabled() == validation or torch.is_autocast_enabled()
                or not all(t.is_cuda and t.is_contiguous() and not t.requires_grad for t in args)
                or args[0].device.index != torch.cuda.current_device()
                or not all(p.requires_grad and p.dtype == torch.float32 for p in params)):
            return eager(batch, model=model, evaluation_metrics=validation)
        # Adam changes values in-place. Parameter versions change on every
        # update, while replacing or moving storage must invalidate capture.
        signature = (model.board, tuple(batch), tuple((x.shape, x.dtype, x.device) for x in args),
                     tuple((id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, t.device)
                           for t in (*params, *model.buffers())),
                     torch.cuda.current_stream().cuda_stream, torch.backends.cuda.matmul.allow_tf32,
                     torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled())
        entry = (model, validation)
        if entry not in self.entries:
            if len(self.entries) >= 12 or torch.cuda.mem_get_info(args[0].device)[0] < 1 << 30:
                self.skips += 1
                return eager(batch, model=model, evaluation_metrics=validation)
            # A live autograd tape on the default stream can make CUDA
            # capture of backward wait on the legacy stream. Keep only
            # detached values until both graphs have finished capturing.
            if not validation:
                with torch.no_grad():
                    probe, _ = eager(batch, model=model)
                if not torch.isfinite(sum(probe.values())):
                    return eager(batch, model=model)
            names = tuple(batch)

            def objective(*inputs):
                data = dict(zip(names, inputs))
                losses, metrics = eager(data, model=model)
                return losses, {k: v.detach() for k, v in metrics.items()}

            # Only the batch is static storage. Pass live parameters explicitly
            # so autograd propagates their gradients and Adam updates in place.
            try:
                if validation:
                    graph = _capture_validation(model, batch, eager)
                else:
                    sample = tuple(x.clone() for x in args) + params
                    graph = torch.cuda.make_graphed_callables(objective, sample, num_warmup_iters=2)
                expected = eager(batch, model=model, evaluation_metrics=validation)
                if not _matches(expected, graph(*args, *params), () if validation else params):
                    logging.getLogger(__name__).warning("Graph parity failed, using eager")
                    graph = None
            except RuntimeError as exc:
                if not isinstance(exc, torch.cuda.OutOfMemoryError) and not any(
                        text in str(exc).lower() for text in ("stream is capturing", "cudaerrorstreamcaptureunsupported")):
                    raise
                torch.cuda.synchronize(args[0].device)
                logging.getLogger(__name__).warning("Capture unavailable, using eager: %s", exc)
                graph = None
            self.entries[entry] = (signature, graph)
        key, graph = self.entries[entry]
        if graph is None or key != signature:
            self.skips += 1
            return eager(batch, model=model, evaluation_metrics=validation)
        self.replays += 1
        return graph(*args, *params)


def _capture_validation(model, batch, eager):
    # Static targets as well as observations must be refreshed on every batch.
    static = {key: v.clone() for key, v in batch.items()}
    stream = torch.cuda.Stream(device=static["score"].device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            eager(static, model=model, evaluation_metrics=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = eager(static, model=model, evaluation_metrics=True)
    torch.cuda.current_stream().wait_stream(stream)

    def replay(*args):
        for target, arg in zip(static.values(), args):
            target.copy_(arg)
        graph.replay()
        return result
    return replay
