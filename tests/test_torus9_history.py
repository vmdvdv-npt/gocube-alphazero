import json
from pathlib import Path

import pytest

from gocube_history.__main__ import main
from gocube_history.analysis import BudgetGraph, Fit, analyze, rating_edges, score_interval
from gocube_history.catalog import checkpoint_key, fact, load, save
from gocube_history.collect import generation_metrics, ingest, split_snapshot_work
from gocube_history.evaluations import arena_directory, merge_arena, paired_games


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(n):
    return f"sha256:{n:064x}"


def checkpoint(n, lineage="current"):
    return {"lineage": lineage, "id": f"M{n}", "sha256": sha(100 + n)}


def row(ref, parent=None, *, search=None, fresh=(), replay=(), root=False):
    return {
        "checkpoint": ref, "parent": parent, "generation": int(ref["id"][1:]), "ancestry_root": root,
        "kind": "training", "sources": {}, "fresh": list(fresh), "replay_inputs": list(replay), "config": {},
        "metrics": {"simulations": fact(search, "telemetry")} if search is not None else {},
    }


def test_pcr_uses_observed_mode_distribution_and_preserves_missing_counts():
    summary = {
        "search_mode": "pcr", "raw_positions": 100, "pcr_cheap_positions": 80,
        "pcr_full_positions": 20, "pcr": {"cheap_simulations": 100, "full_simulations": 400, "full_probability": .33},
    }
    args = ("summary", {"mcts_simulations": 400}, "config", [], "training", ("source", None, None), [])
    metrics, pcr = generation_metrics(summary, *args)
    assert pcr["full_moves"] == 20
    assert metrics["moves"]["value"] == 100
    assert metrics["simulations"] == fact(16_000, ["summary", "config"], "estimated", "observed moves × assigned PCR budgets")
    metrics, _ = generation_metrics({**summary, "pcr_full_positions": 10}, *args)
    assert "simulations" not in metrics
    metrics, _ = generation_metrics({**summary, "simulations_executed": 15_999}, *args)
    assert metrics["simulations"]["quality"] == "exact"


def test_offline_replay_preserves_optimizer_work_and_adds_zero_self_play():
    metrics, _ = generation_metrics(
        {"updates": 17, "processed_samples": 1088, "games": 256}, "summary",
        {"mcts_simulations": 200}, "config", [], "offline", ("ledger", None, 64), [],
    )
    assert metrics["simulations"] == fact(0, "ledger", basis="no new self-play")
    assert metrics["games"]["value"] == 0
    assert metrics["updates"]["value"] == 17
    assert metrics["samples"]["value"] == 1088


def test_shared_ancestors_reused_replay_and_missing_sources():
    original, first, branch, later, lost = [checkpoint(n) for n in range(5)]
    asset, new, missing = sha(7), sha(8), sha(9)
    rows = [
        row(original, search=0, root=True), row(first, original, search=20, fresh=[asset]),
        row(branch, first, search=30, fresh=[new]),
        row(later, first, search=0, replay=[asset, new, new, missing]),
        row(lost, later),
    ]
    graph = BudgetGraph({checkpoint_key(r["checkpoint"]): r for r in rows})
    b = graph.budget(checkpoint_key(lost))
    assert len(b.chain) == 4
    assert graph.measure(b, "simulations") == {
        "known": 50, "exact": 50, "estimated": 0, "counts": {"exact": 4, "estimated": 0, "unknown": 2},
    }


def test_resume_snapshot_splits_optimizer_updates_and_keeps_one_fresh_workload():
    parent, snapshot, complete = checkpoint(0), checkpoint(1), checkpoint(2)
    a = row(snapshot, parent, fresh=[sha(5)], search=200)
    b = row(complete, parent, fresh=[sha(5)], search=200)
    a["metrics"]["updates"] = fact(40, "evidence")
    b["metrics"]["updates"] = fact(80, "summary")
    a["kind"] = "training_snapshot"
    a["generation"] = b["generation"]
    source = row(parent, search=0, root=True)
    rows = {checkpoint_key(r["checkpoint"]): r for r in [source, a, b]}
    split_snapshot_work(rows)
    graph = BudgetGraph(rows)
    budget = graph.budget(checkpoint_key(complete))
    assert graph.measure(budget, "simulations")["known"] == 200
    assert graph.measure(budget, "updates")["known"] == 80
    assert b["parent"] == parent
    assert b["budget_parent"] == snapshot


def test_technical_arena_is_saved_but_excluded_and_scales_stay_separate(tmp_path):
    refs = {role: {"lineage_id": "current", "checkpoint_id": f"M{n}", "sha256": checkpoint(n)["sha256"]}
            for role, n in (("candidate", 1), ("reference", 0))}
    def arena(key, sims, technical=0, komi=1.5, rules=sha(4), candidate=None):
        directory = tmp_path / key
        checkpoints = refs if candidate is None else {**refs, "candidate": {
            "lineage_id": "other", "checkpoint_id": f"M{candidate}", "sha256": checkpoint(candidate)["sha256"]}}
        put(directory / "manifest.json", {"evaluation_id": key, "checkpoint_references": checkpoints, "validity": "VALID"})
        put(directory / "summary.json", {
            "W/L/D": [50, 45, 5], "valid_games": 100, "technical_games": technical, "games": 100 + technical,
            "scientific_contract": {"simulations": sims, "komi": komi, "rules_fingerprint": rules},
        })
        return arena_directory(directory, None, {})
    catalog = load(tmp_path / "new.json")
    for edge in [arena("sixty-four", 64), arena("two-hundred", 200), arena("technical", 64, 1),
                 arena("other-komi", 64, komi=.5), arena("other-rules", 64, rules=sha(5))]:
        merge_arena(catalog["arenas"], edge)
    model = analyze(catalog, "current", "current/M0")
    assert model["arenas"] == 5
    assert model["valid_arenas"] == model["ranked_arenas"] == 4
    assert len(model["ranked"]) == len(rating_edges(catalog)) == 4
    assert sorted(s["protocol"]["simulations"] for s in model["ranked"]) == [64, 64, 64, 200]


def test_paired_start_evidence_and_graph_fit():
    a, b, c = [checkpoint(n) for n in range(3)]
    def edge(candidate, reference, w, l, key):
        return {"candidate": candidate, "reference": reference, "wld": [w, l, 0], "valid_games": w + l,
                "pairs": [], "id": key, "startset_sha256": None}
    edges = [edge(b, a, 62, 38, "10"), edge(c, b, 60, 40, "21"), edge(c, a, 34, 66, "20")]
    keys = [checkpoint_key(ref) for ref in (a, b, c)]
    fit = Fit(keys, edges, keys[0])
    ab, ac = [fit.difference(key, keys[0]) for key in keys[1:]]
    assert ab[0] > ac[0]
    assert ac[1] < ac[0] < ac[2]
    aggregate = edge(b, a, 40, 40, "example")
    pairs = [[f"start-{i}", 4 if i < 9 else 0 if i < 18 else 2] for i in range(40)]
    known = {**aggregate, "pairs": pairs}
    assert score_interval(known)[3] == "paired start-cluster"
    assert score_interval(aggregate)[1] < score_interval(known)[1]


def test_pair_ingestion_verifies_colors_and_outcomes(tmp_path):
    path = tmp_path / "games.jsonl"
    rows = [
        {"candidate_black": True, "mapped_result": "A_WIN", "pair_id": "p", "start_id": "s", "action_trace": [1]},
        {"candidate_black": False, "mapped_result": "DRAW", "pair_id": "p", "start_id": "s", "action_trace": [2, 3]},
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert paired_games(path, [1, 0, 1], 2) == ([["s", 3]], None, None, 3)
    assert not paired_games(path, [2, 0, 0], 2)[0]


def test_ingest_resume_is_idempotent_and_report_rebuilds_without_artifacts(tmp_path):
    runs = tmp_path / "runs"
    root = runs / "torus9/active/current"
    manifest = {
        "topology": "torus9", "lineage_id": "current", "m0": {"fresh_initialization": True},
        "created_at": "2026-01-01T00:00:00Z",
        "checkpoint_hashes": {f"checkpoints/M{n}.pt": checkpoint(n)["sha256"] for n in range(2)},
    }
    put(root / "manifest.json", manifest)
    put(root / "resolved-config.json", {"self_play": {"mcts_simulations": 64}})
    put(root / "checkpoints/M0.metadata.json", {"adam_step": 0})
    put(root / "iter-01-summary.json", {"games": 64, "total_moves": 5400, "training": {"adam_step_before": 0}})
    put(root / "iter-02-summary.json", {"games": 42, "total_moves": 42})
    arena = runs / "torus9/evaluations/first"
    refs = {role: {"lineage_id": "current", "checkpoint_id": f"M{n}", "sha256": checkpoint(n)["sha256"]}
            for role, n in (("candidate", 1), ("reference", 0))}
    report = {"candidate": "M1", "reference": "M0", "W/L/D": [6, 4, 0], "valid_games": 10,
              "technical_games": 0, "games": 10, "validity": "VALID",
              "scientific_contract": {"simulations": 64, "komi": 1.5, "rules_fingerprint": sha(7)}}
    put(arena / "manifest.json", {"evaluation_id": "first", "validity": "VALID", "checkpoint_references": refs})
    put(arena / "summary.json", report)
    put(root / "runtime/state.json", {"arena_results": [
        {"evaluation_id": "first", "summary": report, "identity": refs},
    ]})
    # No model files are present. A summary without a manifest identity is in progress.
    catalog_path, report_path = tmp_path / "catalog.json", tmp_path / "report.html"
    args = ["--lineage", "current", "--reference", "current/M0", "--runs", str(runs),
            "--catalog", str(catalog_path), "--output", str(report_path)]
    main(["rebuild", *args], repo=tmp_path)
    original = catalog_path.read_bytes(), report_path.read_bytes()
    def benchmark_marker(html):
        embedded = html.split(b'id="report-data">', 1)[1].split(b"</script>", 1)[0]
        return json.loads(embedded)["benchmarks"]["marker"]["known"]

    assert benchmark_marker(original[1]) == 345_600
    main(["update", *args], repo=tmp_path)
    assert original == (catalog_path.read_bytes(), report_path.read_bytes())
    data = load(catalog_path)
    assert len(data["checkpoints"]) == 2
    assert len(data["arenas"]) == 1
    result = analyze(data, "current", "current/M0")
    assert result["totals"]["simulations"]["known"] == 345_600
    manifest["checkpoint_hashes"]["checkpoints/M2.pt"] = checkpoint(2)["sha256"]
    put(root / "manifest.json", manifest)
    put(root / "checkpoints/M2.metadata.json", {"parent_checkpoint": {
        "lineage_id": "current", "checkpoint_id": "M1", "sha256": checkpoint(1)["sha256"]}})
    main(["update", *args], repo=tmp_path)
    assert len(load(catalog_path)["checkpoints"]) == 3
    updated_html = report_path.read_bytes()
    assert benchmark_marker(updated_html) == 345_600 + 42 * 64
    main(["report", *args, "--runs", str(tmp_path / "unavailable")], repo=tmp_path)
    assert report_path.read_bytes() == updated_html
    assert b"https://" not in updated_html
    assert b"Recovered self-play simulations" in updated_html


def test_cycle_is_reported():
    ref = checkpoint(1)
    graph = BudgetGraph({checkpoint_key(ref): row(ref, ref)})
    with pytest.raises(ValueError, match="ancestry cycle"):
        graph.budget(checkpoint_key(ref))


def test_partial_replay_with_aggregate_counters_keeps_missing_coverage():
    a, b, c, d = [checkpoint(n) for n in range(4)]
    shards = [sha(1), sha(2)]
    rows = [row(a, search=0, root=True), row(b, a, search=200, fresh=shards),
            row(c, a, search=0, replay=shards[:1]), row(d, c, search=0, replay=shards[1:])]
    graph = BudgetGraph({checkpoint_key(r["checkpoint"]): r for r in rows})
    partial = graph.measure(graph.budget(checkpoint_key(c)), "simulations")
    assert partial["known"] == 0 and partial["counts"]["unknown"] == 1
    complete = graph.measure(graph.budget(checkpoint_key(d)), "simulations")
    assert complete["known"] == 200 and complete["counts"]["unknown"] == 0
