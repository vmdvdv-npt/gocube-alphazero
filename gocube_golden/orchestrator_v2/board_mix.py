"""Deterministic board and komi allocation for frozen and online self-play."""
from __future__ import annotations
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from itertools import zip_longest
from math import gcd, isfinite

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


def scheduled_komi(weights, completed):
    """Return the next komi and completed batch counts relative to the job parent."""
    if (not isinstance(weights, Mapping) or len(weights) < 2
            or not set(weights) <= {str(k) for k in multi_value.KOMI}
            or any(type(w) is not int or w <= 0 for w in weights.values())):
        raise ValueError("komi_schedule requires positive integer weights for at least two V5 komi values")
    if completed < 0:
        raise ValueError("komi_schedule generation precedes job parent")
    divisor = gcd(*weights.values())
    ratios = {k: weights[k] // divisor for k in sorted(weights)}
    total = sum(ratios.values())
    cycles, remainder = divmod(completed, total)
    counts = dict.fromkeys(ratios, 0)
    for i in range(1, remainder + 2):
        key = max(ratios, key=lambda k: i * ratios[k] - total * counts[k])
        if i <= remainder:
            counts[key] += 1
    return key, {k: cycles * ratios[k] + counts[k] for k in ratios}


@dataclass(frozen=True)
class BoardMix:
    games: dict[str, int]
    updates: dict[str, int]
    referee: dict | None = None
    komi_mix: Mapping | None = None
    mcts_mix: Mapping | None = None
    scheduled: bool = False
    komi_round: bool = False

    @classmethod
    def parse(cls, weights, games, updates, *, referee=None, komi_mix=None, mcts_mix=None,
              komi_schedule=None, completed=0, komi_round=False):
        if (not isinstance(weights, Mapping) or not weights or not set(weights) <= BOARDS.keys()
                or any(type(w) is not int or w <= 0 for w in weights.values())):
            raise ValueError("board_mix requires positive integer weights for one or more of 9, 13, 16, 19")
        minimum = 1 if updates is None else 2
        sizes = allocate(weights, games, minimum)
        steps = {} if updates is None else allocate(weights, updates, 1)
        if mcts_mix is not None and (
                not isinstance(mcts_mix, Mapping) or len(mcts_mix) < 2
                or any(not isinstance(k, str) or not k.isascii() or not k.isdecimal() or k.startswith("0")
                       for k in mcts_mix)
                or any(type(w) not in (int, float) or w <= 0 or (type(w) is float and not isfinite(w))
                       for w in mcts_mix.values())):
            raise ValueError("mcts_mix requires positive finite weights for at least two positive integer budgets")
        if type(komi_round) is not bool or (komi_round and komi_schedule is None):
            raise ValueError("komi_round requires komi_schedule")
        if komi_schedule is not None:
            if set(weights) != {"9"} or komi_mix is not None or updates is None:
                raise ValueError("komi_schedule requires online Torus9 training without komi_mix")
            key, _ = scheduled_komi(komi_schedule, completed)
            if komi_round:
                keys = sorted(komi_schedule, key=float)
                if len(set(komi_schedule.values())) != 1 or games % len(keys) or games // len(keys) < 2:
                    raise ValueError("komi_round requires equal weights and equal cohorts of at least two games")
                return cls({f"9@{k}": games // len(keys) for k in keys}, {}, referee,
                           komi_schedule, mcts_mix, scheduled=True, komi_round=True)
            return cls({f"9@{key}": games}, {}, referee, komi_schedule, mcts_mix, scheduled=True)
        if komi_mix is None:
            return cls(sizes, steps, referee, None, mcts_mix)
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

        return cls(split(sizes, minimum), split(steps, 1), referee, komi_mix, mcts_mix)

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
        keys = [f"9@{k}" for k in sorted(self.komi_mix)] if self.scheduled else self.games
        for key in keys:
            board = self.board(key)
            referee = golden2.referee_contract(board.komi) if self.komi_mix else self.referee
            targets[key] = board.target_fingerprint(referee)
        return targets

    def waves(self):
        """One shard per active komi at a time, with stable generation offsets."""
        if not self.komi_mix or self.komi_round:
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

    @cached_property
    def budgets(self):
        if not self.mcts_mix:
            return {}
        ratios = {k: Fraction(str(w)) for k, w in self.mcts_mix.items()}
        return {key: allocate(ratios, count, 0, tie_break=int) for key, count in self.games.items()}

    def _plan(self):
        offset = 0
        for key, games in self.games.items():
            first = True
            # Put the largest cohort first for the initial validation split.
            counts = self.budgets.get(key, {None: games})
            for budget, count in sorted(counts.items(), key=lambda item: -item[1]):
                for start in range(0, count, 128):
                    number = min(128, count - start)
                    yield (offset, number, self.board(key), first), int(budget) if budget else None
                    first = False
                    offset += number

    @cached_property
    def shard_budgets(self):
        return {item[0]: budget for item, budget in self._plan()}

    def shards(self):
        for item, _ in self._plan():
            yield item

    def collection_groups(self, mode):
        """Keep storage chunks separate from engine calls for a single condition."""
        if len(self.games) != 1 or self.mcts_mix or self.komi_mix:
            raise ValueError("Streaming collection requires one homogeneous condition")
        if mode == "serial":
            return [range(offset, offset + size) for offset, size, _, _ in self.shards()]
        if mode != "continuous":
            raise ValueError("Unknown collection mode")
        return [range(sum(self.games.values()))]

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


def game_identity(run_id, generation, index):
    return f"{run_id}-g{generation:04d}-game-{index:04d}"


def generate_shard(selfplay, model, actor, *, play, run_id, generation, offset, number,
                   game_indices=None, game_slots=None,
                   referee_options, budget=None, **kwargs):
    """Use the same game identities, search settings and scoring in both outputs."""
    from ..torus9_pcr import resolve_search_mode
    caps = resolve_search_mode(play)
    if "mcts_mix" in play:
        if caps or str(budget) not in play["mcts_mix"]:
            raise ValueError("mcts_mix requires a fixed shard budget")
    elif budget is not None:
        raise ValueError("Unexpected shard budget")
    if "komi_mix" in play or "komi_schedule" in play:
        referee_options = {"referee": golden2.referee_contract(actor.board.komi)}
    if game_slots is None:
        indices = range(offset, offset + number) if game_indices is None else game_indices
        game_slots = ((generation, index) for index in indices)
    elif game_indices is not None:
        raise ValueError("Specify exactly one source of game slots")
    ids = [game_identity(run_id, g, index) for g, index in game_slots]
    if len(ids) != number or len(set(ids)) != number:
        raise ValueError("Mismatch in requested game identities")
    result = selfplay(model, run_id=run_id, ids=ids, offset=offset,
                    simulations=caps.full_simulations if caps else budget or int(play["mcts_simulations"]),
                    **({"search_mode": "pcr", "pcr": dict(play["pcr"])} if caps else {}),
                    **({"search_backend": play["search_backend"]} if "search_backend" in play else {}),
                    **({"tree_reuse": True} if play.get("tree_reuse") else {}),
                    **({"board_model": actor} if "board_mix" in play else {}),
                    **referee_options, **kwargs)
    if budget is not None and any(
            p.search_mode != "fixed" or p.search_simulations != budget or not p.training_eligible
            for record in result.records for p in record.positions):
        raise ValueError("Fixed MCTS budget or position eligibility mismatch")
    return result


def training_batches(waves, plan, continuous):
    """Coalesce ordered waves only while every condition keeps its worker share.

    The signature includes both board/komi and search budget. The original
    wave order is retained for replay and validation after all lanes finish.
    """
    pending = []
    signature = None

    def emit(group):
        if len(group) == 1:
            return False, group[0]
        return True, group

    for wave in waves:
        if not continuous:
            yield False, wave
            continue
        key = tuple((board, plan.shard_budgets.get(offset) if plan is not None else None)
                    for offset, _, board, _ in wave)
        if pending and key != signature:
            yield emit(pending)
            pending = []
        pending.append(wave)
        signature = key
    if pending:
        yield emit(pending)
