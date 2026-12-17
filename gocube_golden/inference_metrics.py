"""Bounded inference summaries shared by Arena and cooperative self-play."""
from collections import Counter, deque
import math


class Samples:
    """Lifetime statistics plus an explicit, bounded recent-sample window.

    Do not expose a sequence: lifetime size and recent window size differ.
    """

    def __init__(self, limit=4096, *, histogram=False):
        self.recent = deque(maxlen=limit)
        self.count = 0
        self.total = 0.
        self.minimum = self.maximum = None
        self.histogram = Counter() if histogram else None

    def append(self, value):
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        self.recent.append(value)
        if self.histogram is not None:
            self.histogram[value] += 1

    def extend(self, items):
        for value in items:
            self.append(value)

    def __len__(self):
        return self.count

    @property
    def mean(self):
        return self.total / self.count if self.count else 0.0

    def percentile(self, q):
        # Bounded recent summary; lifetime extrema/mean stay exact.
        values = sorted(self.recent)
        return values[max(0, math.ceil(q * len(values)) - 1)] if values else 0

    def summary(self):
        return {"count": self.count, "mean": self.mean,
                "p50": self.percentile(.50), "p95": self.percentile(.95), "p99": self.percentile(.99),
                "max": self.maximum or 0.0, "recent_samples": len(self.recent)}


class InferenceTiming:
    def __init__(self, names=()):
        self.stats = {k: Samples() for k in names}

    def add(self, name, milliseconds):
        if name not in self.stats:
            self.stats[name] = Samples()
        self.stats[name].append(max(0.0, milliseconds))

    def summary(self):
        return {k: value.summary() for k, value in self.stats.items()}
