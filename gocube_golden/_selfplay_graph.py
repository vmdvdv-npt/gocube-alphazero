"""Exact-shape CUDA graphs for one immutable V5 self-play actor."""

import torch


class _GraphForward:
    """One dispatcher consumes both logits before issuing the next request."""

    def __init__(self, model):
        self.model = model
        self.graphs = {}
        self.seen = {}

    def __call__(self, batch):
        rows = batch.shape[0]
        # Full workers contribute four rows. Never pad or capture rare tail shapes.
        if rows % 4 or not 4 <= rows <= 64:
            return self.model(batch)
        if rows not in self.graphs:
            count = self.seen.get(rows, 0) + 1
            self.seen[rows] = count
            if count < 32:
                return self.model(batch)
            with torch.cuda.device(batch.device):
                # Keep headroom for training and other GPU users. Recheck only
                # periodically when free memory is low.
                if torch.cuda.mem_get_info()[0] < 1024**3:
                    self.seen[rows] = 0
                    return self.model(batch)
                self.graphs[rows] = self._capture(batch)
        graph, static, outputs = self.graphs[rows]
        static.copy_(batch)
        graph.replay()
        return outputs

    def _capture(self, batch):
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            static = batch.clone()
            for _ in range(3):
                self.model(static)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                outputs = self.model(static)
        current.wait_stream(stream)
        static.record_stream(current)
        for output in outputs:
            output.record_stream(current)
        return graph, static, outputs
