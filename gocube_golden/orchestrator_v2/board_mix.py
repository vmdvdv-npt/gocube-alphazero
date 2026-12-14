"""Deterministic board and komi allocation for frozen and online self-play."""
from __future__ import annotations
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import zip_longest
from math import isfinite

from .. import golden2, multi_value
from ..board_spec import BoardSpec, TORUS9

BOARDS = {str(size): BoardSpec(size, size, TORUS9.komi) for size in (9, 13, 16, 19)}


def collection_topology(sizes):
    """Single-size collections belong to that torus. Mixed boards share the V5 lineage."""
    return BOARDS[next(iter(sizes))].name if len(sizes) == 1 else TORUS9.name


def allocate(weights, total, minimum, *, tie_break=float):
    """Largest remainders, breaking ties by larger size or komi, independent of JSON key order."""
    denominator = sum(weights.values())
    counts = {key: total * weights[key] // denominator for key in sorted(weights)}
    order = sorted(counts, key=lambda key: (total * weights[key] % denominator, tie_break(key)), reverse=True)
    for key in order[:total - sum(counts.values())]:
        counts[key] += 1
    if min(counts.values()) < minimum:
        raise ValueError("board_mix needs one game per condition and for training two games and one update")
    return counts


@dataclass(frozen=True)
class BoardMix:
    games: dict[str, int]
    updates: dict[str, int]
    referee: dict | None = None
    komi_mix: Mapping | None = None

    @classmethod
    def parse(cls, weights, games, updates, *, referee=None, komi_mix=None):
        if (not isinstance(weights, Mapping) or not weights or not set(weights) <= BOARDS.keys()
                or any(type(w) is not int or w <= 0 for w in weights.values())):
            raise ValueError("board_mix requires positive integer weights for one or more of 9, 13, 16, 19")
        minimum = 1 if updates is None else 2
        sizes = allocate(weights, games, minimum)
        steps = {} if updates is None else allocate(weights, updates, 1)
        if komi_mix is None:
            return cls(sizes, steps, referee)
        if (not isinstance(komi_mix, Mapping) or len(komi_mix) < 2
                or not set(komi_mix) <= {str(k) for k in multi_value.KOMI}
                or any(type(w) not in (int, float) or w <= 0 or (type(w) is float and not isfinite(w))
                       for w in komi_mix.values())):
            raise ValueError("komi_mix requires positive finite weights for at least two V5 komi values")
        # Decimal percentages must break remainder ties exactly like integer ratios.
        ratios = {key: Fraction(str(value)) for key, value in komi_mix.items()}

        def split(counts, minimum):
            return {f"{size}@{komi}": n for size, count in counts.items()
                    for komi, n in allocate(ratios, count, minimum).items()}

        return cls(split(sizes, minimum), split(steps, 1), referee, komi_mix)

    def board(self, key):
        if self.komi_mix:
            size, komi = key.split("@")
            return replace(BOARDS[size], komi=float(komi))
        board = BOARDS[key]
        return replace(board, komi=self.referee["komi"]) if self.referee else board

    def shard_key(self, ref):
        size = ref.get("board_size")
        return f"{size}@{ref.get('komi')}" if self.komi_mix else size

    @property
    def targets(self):
        targets = {}
        for key in self.games:
            board = self.board(key)
            referee = golden2.referee_contract(board.komi) if self.komi_mix else self.referee
            targets[key] = board.target_fingerprint(referee)
        return targets

    def waves(self):
        """One shard per active komi at a time, with stable generation offsets."""
        if not self.komi_mix:
            for shard in self.shards():
                yield [shard]
            return
        by_size = {}
        for shard in self.shards():
            board = shard[2]
            by_size.setdefault(board.width, {}).setdefault(board.komi, []).append(shard)
        for queues in by_size.values():
            for wave in zip_longest(*queues.values()):
                yield [item for item in wave if item is not None]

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


def run_wave(play, items, workers):
    """Share the worker budget, preserving permits and deterministic result order."""
    if len(items) == 1:
        return [play(items[0], workers)]
    share, extra = divmod(workers, len(items))
    if not share:
        raise ValueError("Need at least one worker per concurrent self-play shard")
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        futures = [pool.submit(copy_context().run, play, item, share + (i < extra))
                   for i, item in enumerate(items)]
    # A failed sibling must not be hidden by an earlier pause request.
    from .pause import GenerationPaused
    for future in futures:
        if future.exception() is not None and not isinstance(future.exception(), GenerationPaused):
            future.result()
    return [future.result() for future in futures]


def generate_shard(selfplay, model, actor, *, play, run_id, generation, offset, number,
                   referee_options, **kwargs):
    """Use the same game identities, search settings and scoring in both outputs."""
    from ..torus9_pcr import resolve_search_mode
    caps = resolve_search_mode(play)
    if "komi_mix" in play:
        referee_options = {"referee": golden2.referee_contract(actor.board.komi)}
    ids = [f"{run_id}-g{generation:04d}-game-{i:04d}" for i in range(offset, offset + number)]
    return selfplay(model, run_id=run_id, ids=ids, offset=offset,
                    simulations=caps.full_simulations if caps else int(play["mcts_simulations"]),
                    **({"search_mode": "pcr", "pcr": dict(play["pcr"])} if caps else {}),
                    **({"search_backend": play["search_backend"]} if "search_backend" in play else {}),
                    **({"tree_reuse": True} if play.get("tree_reuse") else {}),
                    **({"board_model": actor} if "board_mix" in play else {}),
                    **referee_options, **kwargs)
