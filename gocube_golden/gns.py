"""GoCube Native Search v1. One suspendable search per cooperative lane."""
from __future__ import annotations

from functools import lru_cache
from typing import Mapping

from .provenance import sha256_fingerprint
from .rules import LegalActionContext
from .search import (SearchError, SearchEvaluationRequest, SearchResult,
                     _validated_policy_vector, wdl_to_side_to_move_utility)
from .search_adapter import GoldenSearchAdapter
from .state import PASS, GoldenState, Stone
from .topology import torus

BACKEND = "daoqi-native-v1"
PYTHON = "golden-python"
COLORS = (Stone.EMPTY, Stone.BLACK, Stone.WHITE)


def semantics(reuse):
    return dict(implementation=BACKEND, daoqi="38e31dd05177a3fc6668c006eca74a4c9e983811",
                tree_reuse=reuse, cpuct=.9, cpuct_log=.4, cpuct_base=500,
                stdev_prior=.4, stdev_weight=2, stdev_scale=.85,
                fpu_reduction=.2, root_fpu_reduction=.1, utility="side-to-move W-L",
                budget="new root edge visits", terminal="profile referee")


@lru_cache(maxsize=4)
def _topology(size):
    return torus(size, size)


class NativeTree:
    def __init__(self, tree_reuse):
        self.tree_reuse = tree_reuse
        self.reset()

    def reset(self):
        self.core = self.cached = None

    def advance(self, action, state):
        if self.tree_reuse and self.core is not None:
            child = self.core.advance(state.topology.point_count if action == PASS else action)
            if child is not None and child[0].state_key == state.state_key:
                self.cached = child
                return True
        self.reset()
        return False


class NativeSession:
    def __init__(self, state, settings, *, adapter=None, tree=None, seed=0, evaluation_transform=None):
        from .gns_build import load
        Tree = load().Tree
        from .golden2 import Golden2SearchAdapter

        self.adapter = adapter or GoldenSearchAdapter()
        if type(self.adapter) not in (GoldenSearchAdapter, Golden2SearchAdapter):
            raise SearchError("GNS requires Golden or Golden-2")
        size = state.topology.dimensions[0]
        if size not in (9, 13, 16, 19) or state.topology != _topology(size) or state.is_terminal:
            raise SearchError("GNS requires a nonterminal canonical square torus")
        self.tree = tree or NativeTree(settings.tree_reuse)
        if self.tree.tree_reuse != settings.tree_reuse or settings.simulations <= 0:
            raise SearchError("Invalid GNS settings")
        self.state = state
        self.settings = settings
        self.transform = evaluation_transform
        self.calls = 0
        self.pending = self.result = None
        saved = self.tree.cached
        if not settings.tree_reuse or saved is None or saved[0].state_key != state.state_key:
            self.tree.reset()
            self.tree.core = Tree(size)
            saved = None
        self.core = self.tree.core
        self.core.start(saved, state.board_key, state.superko_history,
                        int(state.side_to_move), state.consecutive_passes)
        # Snapshot before _run can issue even the first backup. A promoted
        # node may have been expanded without any visits to its own edges.
        self.reused_root = saved is not None
        self.inherited_visits = sum(self.core.result()[0]) if self.reused_root else 0
        self.remaining = settings.simulations
        if saved is None:
            self._request(self.core.descend())
        else:
            _, base, self.context = saved
            self._priors(base, state, self.context)
            self._run()

    def _request(self, leaf):
        parent, colors, side, passes, legal, mask = leaf
        if parent is None:
            state = self.state
        else:
            state = GoldenState._from_trusted_transition(
                parent[0], stones=tuple(map(COLORS.__getitem__, colors)), side_to_move=Stone(side),
                consecutive_passes=passes, append_board_key=None if passes else tuple(colors))
        if state.is_terminal:
            self.core.finish(None, self.adapter.terminal_utility(state))
            return
        context = LegalActionContext(state.state_key, tuple(legal[:-1]) + (PASS,), tuple(mask))
        if parent is None:
            self.context = context
        self.pending = SearchEvaluationRequest(state, context)

    def _priors(self, base, state, context):
        evaluation = self.transform(base, state, context) if self.transform and state is self.state else base
        policy = evaluation.policy
        if isinstance(policy, Mapping):
            weights = _validated_policy_vector(evaluation, state, self.adapter)
            policy = tuple(weights[a] for a in self.adapter.action_space(state))
        self.core.priors(policy)

    def resume(self, evaluation):
        if self.pending is None:
            raise SearchError("GNS has no pending evaluation")
        state, context = self.pending.state, self.pending.legal_context
        utility = wdl_to_side_to_move_utility(evaluation.wdl)
        self._priors(evaluation, state, context)
        saved = (state, evaluation, context)
        self.core.finish(saved, utility)
        if state is self.state:
            self.tree.cached = saved
        self.calls += 1
        self.pending = None
        self._run()
        return self.advance()

    def _run(self):
        while self.remaining:
            self.remaining -= 1
            leaf = self.core.descend()
            if leaf is not None:
                self._request(leaf)
                if self.pending:
                    return
        counts, values = self.core.result()
        total = sum(counts)
        if total - self.inherited_visits != self.settings.simulations:
            raise SearchError("GNS new root edge count differs from search budget")
        best = counts.index(max(counts))
        self.result = SearchResult(
            action=PASS if best == len(counts) - 1 else best,
            legal_actions=self.context.actions, root_visits=tuple(counts),
            pi=tuple(n / total for n in counts), simulations=self.settings.simulations,
            evaluator_calls=self.calls, implementation_id=BACKEND,
            implementation_fingerprint=sha256_fingerprint(semantics(self.settings.tree_reuse)),
            root_q=tuple(v if n else None for v, n in zip(values, counts)),
            legal_action_mask=self.context.action_mask)

    def advance(self):
        return self.pending or self.result


def comparison_stats(records, backends, summary):
    """Aggregate both roles independently, even with identical checkpoint hashes."""
    import math
    import statistics

    def elo(score):
        if score is None or score <= 0 or score >= 1:
            return None
        return 400 * math.log10(score / (1 - score))

    valid = [row for row in records if row["technical_termination"] is None]
    score = (summary["wins"] + .5 * summary["draws"]) / len(valid) if valid else None
    interval = summary["95_percent_hoeffding_interval"]
    colors = {}
    for black in (True, False):
        outcomes = [r["mapped_result"] for r in valid if r["candidate_black"] == black]
        colors["black" if black else "white"] = [outcomes.count(k) for k in ("A_WIN", "B_WIN", "DRAW")]
    def aggregate(moves, name):
        stats = {"backend": name, "moves": len(moves)}
        for field in ("simulations", "nn_evaluations", "reused_visits", "move_seconds",
                      "search_seconds", "inference_wait_seconds"):
            stats[field] = sum(m[field] for m in moves)
        if moves:
            times = [m["move_seconds"] for m in moves]
            elapsed = sum(times)
            stats.update(mean_move_seconds=statistics.mean(times), median_move_seconds=statistics.median(times),
                         simulations_per_lane_second=stats["simulations"] / elapsed,
                         nn_rows_per_lane_second=stats["nn_evaluations"] / elapsed,
                         moves_per_lane_second=len(moves) / elapsed)
        return stats

    stats = {}
    for role, name in backends.items():
        moves = [m for r in records for m in r["action_trace"] if m["player"] == role and "backend" in m]
        stats[role] = aggregate(moves, name)
        stats[role]["fixed_starts"] = aggregate([m for m in moves if m["ply"] == 1], name)
    return dict(search_stats=stats, candidate_score=score, candidate_elo=elo(score),
                paired_elo_95=[elo(x) for x in interval] if interval else None,
                candidate_wld_by_color=colors)
