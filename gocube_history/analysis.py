"""Budget accounting and relative Elo computed from the compact catalog."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import log, log2, sqrt
import re

import numpy as np

from .catalog import METRICS, checkpoint_key, compact, label

ELO_SCALE = 400 / log(10)
Z95 = 1.959963984540054
HOEFFDING_95 = sqrt(log(40) / 2)
SEARCH_METRICS = {"games", "moves", "simulations", "inference_requests", "selfplay_seconds"}


def total(items: list[dict | None], gaps: int = 0) -> dict:
    sums = {"exact": 0, "estimated": 0}
    counts = {"exact": 0, "estimated": 0, "unknown": gaps}
    for item in items:
        if item:
            sums[item["quality"]] += item["value"]
            counts[item["quality"]] += 1
        else:
            counts["unknown"] += 1
    return {**sums, "known": sums["exact"] + sums["estimated"], "counts": counts}


@dataclass(frozen=True)
class Budget:
    chain: tuple
    training: frozenset
    selfplay: frozenset
    gaps: frozenset
    imported: frozenset = frozenset()


class BudgetGraph:
    def __init__(self, checkpoints):
        self.rows = checkpoints
        self.memo = {}
        self.by_shards = defaultdict(set)
        self.by_hash = defaultdict(list)
        self.owner = {}
        self.shards_by_owner = {}
        for key, row in sorted(checkpoints.items()):
            self.by_hash[row["checkpoint"]["sha256"]].append(key)
            fresh = tuple(sorted(row.get("fresh", [])))
            # The exact same fresh artifact set is evidence of reused work.
            self.owner[key] = self.owner.setdefault(fresh, key) if fresh else key
            self.shards_by_owner[self.owner[key]] = frozenset(fresh)
            for shard in fresh:
                self.by_shards[shard].add(self.owner[key])

    def parent(self, row):
        ref = row.get("budget_parent") or row.get("parent")
        key = checkpoint_key(ref)
        if key in self.rows:
            return key
        matches = self.by_hash.get(ref.get("sha256"), []) if ref else []
        return matches[0] if len(matches) == 1 else None

    def budget(self, key, visiting=None):
        if key in self.memo:
            return self.memo[key]
        if key is None or key not in self.rows:
            return Budget((), frozenset(), frozenset(), frozenset())
        visiting = set() if visiting is None else visiting
        if key in visiting:
            raise ValueError(f"Checkpoint ancestry cycle at {key}")
        visiting.add(key)
        row = self.rows[key]
        parent = self.parent(row)
        prev = self.budget(parent, visiting)
        gaps = {gap for gap in prev.gaps if not gap.startswith("replay:")}
        if parent is None and not row["ancestry_root"]:
            gaps.add(f"parent:{key}")
        games = set(prev.selfplay)
        owner = self.owner[key]
        games.add(owner)
        imported = prev.imported.union(row.get("replay_inputs", []))
        covered = set().union(*(self.shards_by_owner[provider] for provider in games))
        pending = imported - covered
        providers = set().union(*(self.by_shards[shard] for shard in pending))
        for provider in sorted(providers):
            shards = self.shards_by_owner[provider]
            if shards <= pending:
                covered.update(shards)
                pending -= shards
                games.add(provider)
        # With only generation-level counters, a partial external import has no
        # defensible attributed total until its complete shard set is known.
        gaps.update(f"replay:{shard}" for shard in pending)
        result = Budget((*prev.chain, key), prev.training | {key}, frozenset(games), frozenset(gaps), imported)
        self.memo[key] = result
        visiting.remove(key)
        return result

    def measure(self, budget, metric):
        keys = budget.selfplay if metric in SEARCH_METRICS else budget.training
        gaps = sum(metric in SEARCH_METRICS or item.startswith("parent:") for item in budget.gaps)
        if metric in SEARCH_METRICS:
            keys, overlaps = self.unique_work(keys)
            gaps += overlaps
        return total([self.rows[key]["metrics"].get(metric) for key in sorted(keys)], gaps)

    def unique_work(self, keys):
        covered = set()
        kept = set()
        overlaps = 0
        for key in sorted(keys, key=lambda k: (-len(self.shards_by_owner[k]), k)):
            shards = self.shards_by_owner[key]
            if covered.intersection(shards):
                overlaps += bool(shards - covered)
            else:
                kept.add(key)
                covered.update(shards)
        return kept, overlaps

    def latest(self, lineage):
        keys = [key for key, row in self.rows.items() if row["checkpoint"]["lineage"] == lineage]
        return max(keys, key=lambda key: (self.rows[key]["generation"] or 0, key)) if keys else None


def arena_protocol(arena, rules_by_corpus):
    if arena.get("historical_golden_elo") is False:
        return None
    if arena["komi"] is None or not arena["simulations_per_move"]:
        return None
    key = (arena["startset_sha256"], arena["komi"])
    observed = rules_by_corpus[key]
    rules = arena["rules_sha256"] or (next(iter(observed)) if len(observed) == 1 and key[0] else None)
    # When rules are unrecorded, only compare within a documented, identical start corpus
    # and contract. Older unqualified scores stay in the catalog.
    if not rules:
        if not arena["startset_sha256"] or not arena["contract"]:
            return None
        rules = f'Unverified · {arena["startset_sha256"]} · {arena["contract"]}'
    return {"komi": arena["komi"], "simulations": arena["simulations_per_move"],
            "rules": rules, "search": arena["search"]}


def rating_edges(catalog):
    by_corpus = defaultdict(set)
    for arena in catalog["arenas"].values():
        if arena.get("historical_golden_elo") is not False and arena["rules_sha256"]:
            by_corpus[(arena["startset_sha256"], arena["komi"])].add(arena["rules_sha256"])
    protocols = defaultdict(list)
    for arena in sorted(catalog["arenas"].values(), key=lambda record: record["id"]):
        if not arena["valid"] or arena["issues"]:
            continue
        protocol = arena_protocol(arena, by_corpus)
        if protocol:
            protocols[compact(protocol)].append(arena)
    return protocols


def components(edges):
    neighbors = defaultdict(set)
    by_vertex = defaultdict(list)
    for i, edge in enumerate(edges):
        a, b = (checkpoint_key(edge[k]) for k in ("candidate", "reference"))
        neighbors[a].add(b)
        neighbors[b].add(a)
        by_vertex[a].append(i)
        by_vertex[b].append(i)
    while neighbors:
        queue = [min(neighbors)]
        component = set()
        edge_ids = set()
        while queue:
            vertex = queue.pop()
            if vertex in neighbors:
                component.add(vertex)
                edge_ids.update(by_vertex[vertex])
                queue.extend(sorted(neighbors.pop(vertex)))
        yield sorted(component), [edges[i] for i in sorted(edge_ids)]


def score(edge):
    wins, _, draws = edge["wld"]
    return (wins + draws / 2) / edge["valid_games"]


def pair_clusters(edge):
    # Multiple occurrences of a start in one report are one cluster.
    result = defaultdict(list)
    for start, score4 in edge["pairs"]:
        result[start].append(score4 / 4)
    return result


def score_interval(edge):
    p = score(edge)
    pairs = pair_clusters(edge)
    n = len(pairs)
    if n >= 30 and 0 < p < 1:
        n_total = edge["valid_games"] / 2
        deviations = [sum(value - p for value in scores) / n_total for scores in pairs.values()]
        se = sqrt(sum(value * value for value in deviations) * n / (n - 1))
        if se > 0:
            half = Z95 * se
            return [p, max(0, p - half), min(1, p + half), "paired start-cluster"]
    n = n or max(1, edge["valid_games"] // 2)
    half = HOEFFDING_95 / sqrt(n)
    return [p, max(0, p - half), min(1, p + half), "conservative bounded-score interval"]


class Fit:
    """Bradley–Terry on win + half-draw scores, with start-cluster uncertainty."""
    def __init__(self, vertices, edges, anchor):
        self.keys = [anchor, *(v for v in vertices if v != anchor)]
        lookup = {key: i for i, key in enumerate(self.keys)}
        design = np.zeros((len(edges), len(self.keys)))
        for i, edge in enumerate(edges):
            design[i, lookup[checkpoint_key(edge["candidate"])]] = 1
            design[i, lookup[checkpoint_key(edge["reference"])]] = -1
        design = design[:, 1:]
        n = np.array([edge["valid_games"] + 1 for edge in edges], dtype=float)
        y = np.array([edge["wld"][0] + edge["wld"][2] / 2 + 0.5 for edge in edges])
        beta = np.zeros(len(self.keys) - 1)
        for _ in range(100):
            p = 1 / (1 + np.exp(-np.clip(design @ beta, -50, 50)))
            hessian = design.T @ ((n * p * (1 - p))[:, None] * design)
            step = np.linalg.solve(hessian, design.T @ (y - n * p))
            beta += step / max(1.0, float(np.max(np.abs(step))))
            if float(np.max(np.abs(step))) < 1e-9:
                break
        else:
            raise ValueError("Bradley–Terry optimization did not converge")
        self.elo = np.r_[0.0, beta * ELO_SCALE]
        self.influence = np.vstack((np.zeros(len(edges)), np.linalg.solve(hessian, design.T))) * ELO_SCALE
        clusters = {}
        self.fallback = []
        for i, edge in enumerate(edges):
            pairs = pair_clusters(edge)
            n_pairs = len(pairs)
            observed = score(edge)
            if n_pairs >= 30 and any(sum(values) != len(values) * observed for values in pairs.values()):
                scale = 2 * sqrt(n_pairs / (n_pairs - 1))
                group = edge["startset_sha256"] or edge["id"]
                for start, scores in pairs.items():
                    vector = clusters.setdefault((group, start), np.zeros(len(edges)))
                    vector[i] = scale * sum(value - observed for value in scores)
                self.fallback.append(0.0)
            else:
                # Bounded pair scores with up to perfect intrapair dependence.
                n_effective = n_pairs or max(1, edge["valid_games"] // 2)
                self.fallback.append(HOEFFDING_95 * edge["valid_games"] / sqrt(n_effective))
        meat = np.array(list(clusters.values())) if clusters else np.zeros((0, len(edges)))
        self.covariance = meat.T @ meat
        self.lookup = lookup

    def difference(self, end, start):
        i, j = self.lookup[end], self.lookup[start]
        influence = self.influence[i] - self.influence[j]
        delta = float(self.elo[i] - self.elo[j])
        # The L1 bound allows arbitrary cross-Arena dependence where pair outcomes are missing.
        paired = Z95 * sqrt(max(0.0, float(influence @ self.covariance @ influence)))
        half = paired + float(np.abs(influence) @ self.fallback)
        return [round(value, 6) for value in (delta, delta - half, delta + half)]


def efficiency_intervals(fit, vertices, graph, main_chain):
    eligible = [key for key in main_chain if key in vertices]
    if len(eligible) < 2:
        return []
    results = []
    start = eligible[0]
    for end in eligible[1:]:
        left, right = graph.budget(start), graph.budget(end)
        if len(right.chain) - len(left.chain) < 3:
            continue
        increment = Budget((), right.training - left.training, right.selfplay - left.selfplay, right.gaps - left.gaps)
        spend = graph.measure(increment, "simulations")
        # A prior unresolved partial import can become attributable at the end
        # of an interval. Its compute predates the interval and cannot break even.
        resolved_import = any(gap.startswith("replay:") for gap in left.gaps - right.gaps)
        if spend["counts"]["unknown"] or resolved_import:
            start = end
            continue
        if spend["known"] < 100_000_000:
            continue
        a = graph.measure(left, "simulations")
        b = graph.measure(right, "simulations")
        values = fit.difference(end, start)
        units = {"100m": 100_000_000 / spend["known"], "1b": 1_000_000_000 / spend["known"]}
        if a["known"] > 0 and not (a["counts"]["unknown"] or b["counts"]["unknown"]):
            units["doubling"] = 1 / log2(b["known"] / a["known"])
        results.append({"start": start, "end": end, "spend": spend,
                        "values": {unit: [round(v * scale, 6) for v in values] for unit, scale in units.items()}})
        start = end
    return results


def analyze(catalog, lineage, reference):
    import json

    graph = BudgetGraph(catalog["checkpoints"])
    latest = graph.latest(lineage)
    main = graph.budget(latest)
    totals = {metric: graph.measure(main, metric) for metric in METRICS}
    project_work, overlaps = graph.unique_work(set(graph.owner.values()))
    project = {metric: graph.measure(Budget((), frozenset(), frozenset(project_work), frozenset()), metric)
               for metric in SEARCH_METRICS}
    for metric in SEARCH_METRICS:
        project[metric]["counts"]["unknown"] += overlaps
    for metric in set(METRICS) - SEARCH_METRICS:
        project[metric] = total([row.get("project_metrics", {}).get(metric, row["metrics"].get(metric))
                                 for _, row in sorted(graph.rows.items())])
    arenas = list(catalog["arenas"].values())
    arena_totals = {metric: total([row["metrics"].get(metric) for row in arenas])
                    for metric in ("games", "moves", "simulations", "arena_seconds", "inference_requests")}
    ranked = []
    for protocol, edges in sorted(rating_edges(catalog).items()):
        for vertices, subset in components(edges):
            common = [key for key in main.chain if key in vertices]
            fixed = [key for key in vertices if key.rsplit("@", 1)[0] == reference]
            anchor = (fixed or common or vertices)[0]
            fit = Fit(vertices, subset, anchor)
            points = {}
            for key in vertices:
                budget = graph.measure(graph.budget(key), "simulations")
                points[key] = {"elo": fit.difference(key, anchor), "budget": budget}
            ranked.append({"protocol": json.loads(protocol), "anchor": anchor, "points": points,
                           "arena_count": len(subset), "main_count": len(common),
                           "efficiency": efficiency_intervals(fit, vertices, graph, main.chain)})
    ranked.sort(key=lambda part: (-part["main_count"], -part["arena_count"], part["anchor"], compact(part["protocol"])))
    recent = [{"candidate": a["candidate"], "reference": a["reference"], "wld": a["wld"],
               "interval": score_interval(a), "search": a["simulations_per_move"], "komi": a["komi"],
               "source": a["sources"], "commit": a["execution_commit"]} for a in arenas
              if a["valid"] and not a["issues"] and a["reference"] and label(a["reference"]) == reference
              and a["candidate"]["lineage"] == lineage]
    def recent_order(row):
        identifier = row["candidate"]["id"]
        match = re.search(r"\d+", identifier)
        return (int(match[0]) if match else -1, identifier, row["source"])
    recent.sort(key=recent_order)
    history = []
    for i, key in enumerate(main.chain):
        row = graph.rows[key]
        budget = graph.budget(key)
        display = {field: row.get(field) for field in ("checkpoint", "kind", "completed_at", "config")}
        display["metrics"] = {metric: {"value": row["metrics"][metric]["value"]}
                              for metric in ("games", "updates") if metric in row["metrics"]}
        display["date_source"] = row["sources"].get("completion")
        history.append({"key": key, "order": i, "row": display,
                        "totals": {m: graph.measure(budget, m) for m in METRICS}})
    coverage = defaultdict(int)
    for key in main.chain:
        coverage[graph.rows[key]["metrics"].get("simulations", {}).get("quality", "unknown")] += 1
    return {"lineage": lineage, "reference": reference, "latest": latest, "history": history,
            "project": project, "arena_totals": arena_totals, "totals": totals, "ranked": ranked, "recent": recent,
            "checkpoints": len(graph.rows), "arenas": len(arenas), "valid_arenas": sum(a["valid"] for a in arenas),
            "ranked_arenas": sum(s["arena_count"] for s in ranked), "coverage": dict(coverage),
            "gaps": sorted(main.gaps)}
