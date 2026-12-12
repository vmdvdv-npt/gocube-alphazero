"""Golden-2. Local area scoring with the pass-alive rules of Daoqi 38e31dd.

Movement, positional superko and the double-pass boundary belong to Golden.
This module only adjudicates the resulting board. No model or oracle is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Iterator

from .provenance import sha256_fingerprint
from .result import DOUBLE_PASS, GoldenResult, Winner
from .rules import apply_action
from .search_adapter import GoldenSearchAdapter, GoldenSearchBoundaryError
from .state import BLACK, EMPTY, WHITE, GoldenState, Stone, initial_state, validate_komi
from .topology import GoldenTopology

ID = "golden-2"


def referee_contract(komi: float) -> dict:
    """Board-independent policy. The caller binds it to a topology per game."""
    return {
        "id": ID, "name": "Golden-2", "version": "graph-area-benson-v1",
        "komi": validate_komi(komi), "ko": "POSITIONAL", "suicide": False,
        "scoring": "AREA", "tax": "NONE", "ending": DOUBLE_PASS,
        "benson_auto_ending": False,
    }


def rules_fingerprint(topology: GoldenTopology, komi: float) -> str:
    return sha256_fingerprint({"topology": topology.fingerprint, "referee": referee_contract(komi)})


@dataclass(frozen=True)
class LivingGroup:
    """Evidence surviving the Benson iteration, with row-major point ids."""

    color: int
    stones: tuple[int, ...]
    vital_regions: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Golden2Score:
    # Same absolute colors as Daoqi's formal_area (0 neutral, 1 Black, 2 White).
    ownership: tuple[int, ...]
    black_area: int
    white_area: int
    komi: float
    margin_black: float
    winner: str
    pass_alive: tuple[LivingGroup, ...]
    dead_stones: tuple[int, ...]
    rules_fingerprint: str


def _components(points: set[int], graph: GoldenTopology) -> Iterator[tuple[int, ...]]:
    """Consume a local set, yielding connected components of its induced graph."""
    while points:
        stack = [points.pop()]
        component = []
        while stack:
            point = stack.pop()
            component.append(point)
            for neighbor in graph.neighbors(point):
                if neighbor in points:
                    points.remove(neighbor)
                    stack.append(neighbor)
        yield tuple(sorted(component))


@dataclass(frozen=True)
class _Region:
    points: tuple[int, ...]
    boundary: frozenset[int]
    vital_for: frozenset[int]
    interior: int
    contains_opponent: bool


def _analyze_color(
    stones: tuple[Stone, ...], graph: GoldenTopology, color: Stone, owners: list[Stone],
) -> tuple[LivingGroup, ...]:
    """Determine life before assigning territories, without removing any stone."""
    groups = {}
    chains_at = {}
    for chain in _components({i for i, c in enumerate(stones) if c == color}, graph):
        if not any(stones[q] == EMPTY for p in chain for q in graph.neighbors(p)):
            raise ValueError("Golden-2 cannot score a chain without liberties")
        groups[chain[0]] = chain
        for point in chain:
            chains_at[point] = chain[0]
    if not groups:
        return ()

    # A region includes opposing stones. With suicide forbidden, the pinned
    # engine tests vitality on empty intersections only. The interior count
    # for the territory test, however, includes opposing stones as well.
    regions = []
    for points in _components({i for i, c in enumerate(stones) if c != color}, graph):
        boundary = set()
        vital = None
        interior = 0
        contains_opponent = False
        for point in points:
            adjacent = {chains_at[q] for q in graph.neighbors(point) if q in chains_at}
            boundary.update(adjacent)
            if not adjacent:
                interior += 1
            if stones[point] == EMPTY:
                vital = adjacent if vital is None else vital & adjacent
            else:
                contains_opponent = True
        if boundary:
            regions.append(_Region(points, frozenset(boundary), frozenset(vital or ()),
                                   interior, contains_opponent))

    # Greatest fixed point. A chain needs two distinct vital regions, each
    # entirely bordered by surviving chains. One removal can invalidate others.
    alive = set(groups)
    while True:
        eyes = {head: [] for head in alive}
        for region in regions:
            if region.boundary <= alive:
                for head in region.vital_for:
                    eyes[head].append(region.points)
        survivors = {head for head in alive if len(eyes[head]) >= 2}
        if survivors == alive:
            break
        alive = survivors

    for head in alive:
        for point in groups[head]:
            owners[point] = color
    for region in regions:
        # Unconditional claims override weak, single-color empty territory.
        # A weak claim can never overwrite a previous unconditional claim.
        strong = region.boundary <= alive and (region.interior <= 1 or not region.contains_opponent)
        if strong or not region.contains_opponent:
            for point in region.points:
                if strong or owners[point] == EMPTY:
                    owners[point] = color
    return tuple(LivingGroup(int(color), groups[h], tuple(sorted(eyes[h]))) for h in sorted(alive))


@lru_cache(maxsize=1024)
def _score(stones: tuple[Stone, ...], topology: GoldenTopology, komi: float) -> Golden2Score:
    owners = [EMPTY] * len(stones)
    black = _analyze_color(stones, topology, BLACK, owners)
    white = _analyze_color(stones, topology, WHITE, owners)
    # Lack of a proof of life does not imply death.
    area = tuple(int(owner or stone) for owner, stone in zip(owners, stones))
    dead = tuple(i for i, stone in enumerate(stones) if stone and area[i] != stone)
    b, w = area.count(BLACK), area.count(WHITE)
    margin = b - w - komi
    winner = "BLACK" if margin > 0 else "WHITE" if margin < 0 else "DRAW"
    return Golden2Score(area, b, w, komi, margin, winner, black + white, dead,
                        rules_fingerprint(topology, komi))


def score_terminal(state: GoldenState) -> Golden2Score:
    if not isinstance(state, GoldenState) or not state.is_terminal:
        raise ValueError("Golden-2 requires a Golden DOUBLE_PASS terminal")
    return _score(state.stones, state.topology, state.komi)


def replay(actions: Iterable[int | str], *, topology: GoldenTopology, komi: float) -> GoldenState:
    """Reconstruct from the empty board, validating every move, even after passes."""
    state = initial_state(topology=topology, komi=komi)
    for action in actions:
        state = apply_action(state, action).after
    if not state.is_terminal:
        raise ValueError("Golden-2 requires a DOUBLE_PASS terminal")
    return state


def score_game(state: GoldenState, actions: Iterable[int | str]) -> Golden2Score:
    if replay(actions, topology=state.topology, komi=state.komi) != state:
        raise ValueError("Golden-2 terminal state differs from the legal history")
    return score_terminal(state)


class Golden2SearchAdapter(GoldenSearchAdapter):
    def terminal_result(self, state: GoldenState) -> GoldenResult:
        if not state.is_terminal:
            raise GoldenSearchBoundaryError("Golden-2 requires a DOUBLE_PASS terminal")
        score = score_terminal(state)
        return GoldenResult(Winner(score.winner), score.black_area, score.white_area, score.komi,
                            score.margin_black, DOUBLE_PASS, score.rules_fingerprint, state.topology.fingerprint)
