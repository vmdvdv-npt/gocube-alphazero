"""Contiguous replay slices for evaluation, in the original game and row order."""
import torch

FIELDS = ("observation", "pi", "z", "ownership", "score")


def eligible_slices(window):
    eligible = getattr(window, "eligible", None)
    if eligible is None:
        for game in window:
            yield game, 0, len(game["score"])
        return
    # Eligible coordinates are relative to the original unfiltered game rows.
    from bisect import bisect_left
    from itertools import groupby
    for index, game in enumerate(window):
        lower = window.cumulative[index - 1] if index else 0
        end = window.cumulative[index]
        selected = eligible[bisect_left(eligible, lower):bisect_left(eligible, end)]
        for _, chunk in groupby(enumerate(selected), lambda item: item[1] - item[0]):
            rows = [row - lower for _, row in chunk]
            yield game, rows[0], rows[-1] + 1


def batches(window, size):
    pieces = []
    count = 0
    for game, start, length in eligible_slices(window):
        while start < length:
            stop = min(length, start + size - count)
            pieces.append((game, start, stop))
            count += stop - start
            start = stop
            if count == size:
                yield pieces, count
                pieces, count = [], 0
    if count:
        yield pieces, count


class ValidationTransfer:
    """Use at most two outstanding host batches. PyTorch owns device storage."""
    def __init__(self, device, size):
        self.size = size
        self.device = device
        self.slots = [None, None]
        self.slot = 0

    def __call__(self, pieces, count):
        slot = self.slots[self.slot]
        if slot is None:
            buffers = {}
            ready = torch.cuda.Event()
        else:
            buffers, ready = slot
            ready.synchronize()
        fields = {}
        for key in FIELDS:
            parts = [game[key][start:stop] for game, start, stop in pieces]
            first = parts[0]
            if not all(p.dtype == first.dtype and p.device.type == "cpu" for p in parts):
                fields[key] = torch.cat(parts)
                continue
            shape = (self.size, *first.shape[1:])
            buf = buffers.get(key)
            if buf is None or buf.shape != shape or buf.dtype != first.dtype:
                try:
                    buf = torch.empty(shape, dtype=first.dtype, pin_memory=True)
                except torch.cuda.OutOfMemoryError:
                    # Pageable memory remains correct on the same stream.
                    buf = torch.empty(shape, dtype=first.dtype)
                buffers[key] = buf
            fields[key] = torch.cat(parts, out=buf[:count])
        result = {k: v.to(self.device, non_blocking=True) for k, v in fields.items()}
        ready.record(torch.cuda.current_stream(self.device))
        self.slots[self.slot] = (buffers, ready)
        self.slot ^= 1
        return result
