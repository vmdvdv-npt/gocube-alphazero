"""Load and analyze the versioned external Go benchmarks."""
from __future__ import annotations

import json
from math import isfinite, log10, log2
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "docs/torus9-history/external"
QUALITY = {"original_numeric", "vector_extracted", "raster_digitized", "derived_estimate", "unknown"}
BUDGET_KINDS = {"counted", "nominal", "derived_estimate"}


def budget_at(point, rule):
    if rule is None or point.get(rule["field"]) is None:
        return None
    source = point[rule["field"]]
    numerator, denominator = rule["numerator"], rule["denominator"]
    if (rule["kind"] not in BUDGET_KINDS or
            any(not isfinite(value) for value in (source, numerator, denominator)) or
            source < 0 or numerator <= 0 or denominator <= 0):
        raise ValueError(f"Invalid simulation budget conversion: {rule}")
    return source * numerator / denominator


def score_elo(score):
    """Convert a fixed-opponent score; endpoint scores are censored."""
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Expected a finite score between 0 and 1")
    return 400 * log10(score / (1 - score)) if 0 < score < 1 else None


def rate_values(first, last):
    a, b = first["sims"], last["sims"]
    delta = last["strength"] - first["strength"]
    values = {"100m": delta * 1e8 / (b - a), "1b": delta * 1e9 / (b - a)}
    if a > 0:
        values["doubling"] = delta / log2(b / a)
    return values


def window(points, minimum_points, minimum_span):
    """Choose non-overlapping endpoint windows on the observed grid."""
    start = None
    intervals = []
    for i, point in enumerate(points):
        if point["sims"] is None or point["strength"] is None:
            start = None
            continue
        if start is None:
            start = i
            continue
        first = points[start]
        if i - start + 1 < minimum_points or point["sims"] - first["sims"] < minimum_span:
            continue
        intervals.append({"start": first["sims"], "end": point["sims"],
                          "first": first["x"], "last": point["x"],
                          "values": rate_values(first, point)})
        start = i
    return intervals


def load_external(directory=DATA_DIR):
    index_path = directory / "benchmarks.json"
    if not index_path.is_file():
        return []
    index = json.loads(index_path.read_text(encoding="utf-8"))
    measurements = json.loads((directory / "points.json").read_text(encoding="utf-8"))
    if index["schema"] != 1 or set(measurements) != set(index["series"]):
        raise ValueError("Invalid benchmark manifest or missing point series")
    series = []
    for key, spec in index["series"].items():
        if spec["quality"] not in QUALITY or spec["stage"] not in ("scratch", "continued"):
            raise ValueError(f"Invalid metadata for {key}")
        points = []
        for row in measurements[key]:
            point = {**row, "sims": budget_at(row, spec["budget"]), "strength": row["y"]}
            if "censor_at_or_below" in spec and row["y"] <= spec["censor_at_or_below"]:
                point["strength"] = None
            if spec.get("fixed_opponent_score"):
                point["strength"] = score_elo(row["y"])
            points.append(point)
        if not points or any(a["x"] >= b["x"] for a, b in zip(points, points[1:])):
            raise ValueError(f"Benchmark steps must increase in {key}")
        usable_budgets = [p["sims"] for p in points if p["sims"] is not None]
        if any(a > b for a, b in zip(usable_budgets, usable_budgets[1:])):
            raise ValueError(f"Benchmark simulation budgets must not decrease in {key}")
        intervals = []
        if spec["rates"]:
            eligible = [p for p in points if p["y"] >= spec.get("rate_floor", float("-inf"))]
            intervals = window(eligible, spec["min_checkpoints"], spec["min_span_simulations"])
        source = index["studies"][spec["study"]]
        series.append({**spec, "id": key, "points": points, "intervals": intervals,
                       "simulation_total": usable_budgets[-1] if usable_budgets else None,
                       "source": source, "point_source": index["inputs"][spec["asset"]][0]})
    return series


def with_history(data, external):
    """Use the current ancestry subtotal and each fitted Arena scale as-is."""
    marker = data["totals"]["simulations"]
    history = {row["key"]: row for row in data["history"]}
    series = []
    for i, component in enumerate(data["ranked"], 1):
        points = []
        for key, row in history.items():
            if key not in component["points"]:
                continue
            entry = component["points"][key]
            y, lo, hi = entry["elo"]
            budget = entry["budget"]
            points.append({"x": row["order"], "sims": budget["known"],
                           "strength": y, "y": y, "lo": lo, "hi": hi,
                           "checkpoint": row["row"]["checkpoint"]["id"], "key": key,
                           "partial": bool(budget["counts"]["unknown"])})
        if not points:
            continue
        by_key = {p["key"]: p for p in points}
        intervals = []
        for interval in component["efficiency"]:
            first, last = by_key[interval["start"]], by_key[interval["end"]]
            intervals.append({"start": first["sims"], "end": last["sims"],
                              "first": first["checkpoint"], "last": last["checkpoint"],
                              "values": {unit: values[0] for unit, values in interval["values"].items()},
                              "bounds": {unit: values[1:] for unit, values in interval["values"].items()}})
        protocol = component["protocol"]
        key = f"gocube-{i}"
        series.append({"id": key, "name": f"GoCube · {points[0]['checkpoint']}–{points[-1]['checkpoint']}"
                       f" · komi {protocol['komi']} / {protocol['simulations']} eval sims (component {i})",
                       "stage": "scratch", "rating_scale": key, "points": points, "intervals": intervals,
                       "budget": {"kind": "derived_estimate", "formula": "Recovered lineage subtotal"},
                       "model": "Torus9 · checkpoint-specific model and settings in Configuration",
                       "metric": "Relative Elo within Arena component", "interval": "GoCube 95% intervals",
                       "quality": "derived_estimate", "original_unit": "checkpoint order",
                       "point_source": "#strength", "limits": "See Evidence for missing ancestry and coverage."})
    return {"marker": marker if data["latest"] else None, "latest": data["latest"],
            "external": external, "gocube": series, "totals": data["totals"]}
