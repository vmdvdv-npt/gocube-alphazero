"""Bounded training-only CUDA graphs. Adam and all integrity gates stay eager."""
import torch

from ..torus9_m137_5ch import MultiValueGraphNet


class TrainingGraphs:
    def __init__(self):
        self.entries = {}
        self.replays = 0
        self.skips = 0

    def losses(self, model, batch, eager):
        args = tuple(batch.values())
        params = tuple(model.parameters())
        if (type(model) is not MultiValueGraphNet or not model.training
                or not torch.is_grad_enabled() or torch.is_autocast_enabled()
                or not all(t.is_cuda and t.is_contiguous() and not t.requires_grad for t in args)
                or not all(p.requires_grad and p.dtype == torch.float32 for p in params)):
            return eager(batch, model=model)
        signature = (model.board, tuple(batch), tuple((x.shape, x.dtype, x.device) for x in args),
                     tuple((id(t), t.data_ptr()) for t in (*params, *model.buffers())),
                     torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled())
        if model not in self.entries:
            if len(self.entries) >= 6 or torch.cuda.mem_get_info(args[0].device)[0] < 1 << 30:
                self.skips += 1
                return eager(batch, model=model)
            names = tuple(batch)

            def objective(*inputs):
                data = dict(zip(names, inputs))
                losses, metrics = eager(data, model=model)
                return losses, {k: v.detach() for k, v in metrics.items()}

            # Only the batch is static storage. Pass live parameters explicitly
            # so autograd propagates their gradients and Adam updates in place.
            sample = tuple(x.clone() for x in args) + params
            graph = torch.cuda.make_graphed_callables(objective, sample, num_warmup_iters=2)
            self.entries[model] = (signature, graph)
        key, graph = self.entries[model]
        if key != signature:
            self.skips += 1
            return eager(batch, model=model)
        self.replays += 1
        return graph(*args, *params)
