"""Deterministic size allocation for a single Torus9 scratch lineage."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..board_spec import BoardSpec, TORUS9

BOARDS = {str(size): BoardSpec(size, size, TORUS9.komi) for size in (9, 13, 16, 19)}


def allocate(weights, total, minimum):
    """Largest remainders, breaking ties by size, independent of JSON key order."""
    denominator = sum(weights.values())
    counts = {key: total * weights[key] // denominator for key in sorted(weights)}
    order = sorted(counts, key=lambda key: (total * weights[key] % denominator, int(key)), reverse=True)
    for key in order[:total - sum(counts.values())]:
        counts[key] += 1
    if min(counts.values()) < minimum:
        raise ValueError("board_mix needs at least two games and one update per selected size")
    return counts


@dataclass(frozen=True)
class BoardMix:
    games: dict[str, int]
    updates: dict[str, int]
    referee: dict | None = None

    @classmethod
    def parse(cls, weights, games, updates, *, referee=None):
        if (not isinstance(weights, Mapping) or len(weights) < 2 or not set(weights) <= BOARDS.keys()
                or any(type(w) is not int or w <= 0 for w in weights.values())):
            raise ValueError("board_mix requires positive integer weights for at least two of 9, 13, 16, 19")
        return cls(allocate(weights, games, 2), allocate(weights, updates, 1), referee)

    def board(self, key):
        board = BOARDS[key]
        return replace(board, komi=self.referee["komi"]) if self.referee else board

    @property
    def targets(self):
        return {key: self.board(key).target_fingerprint(self.referee) for key in self.games}

    def shards(self):
        offset = 0
        for key, games in self.games.items():
            for start in range(0, games, 128):
                number = min(128, games - start)
                yield offset, number, self.board(key), start == 0
                offset += number

    def schedule(self):
        """Spread homogeneous minibatches across the generation, also on resume."""
        total = sum(self.updates.values())
        used = dict.fromkeys(self.updates, 0)
        for i in range(1, total + 1):
            key = max(used, key=lambda k: i * self.updates[k] - total * used[k])
            used[key] += 1
            yield key
