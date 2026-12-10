"""Rebuild benchmark point files from pinned public figures and logs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?"
TOKEN = re.compile(NUMBER + r"|[A-Za-z]")


def vertices(path):
    """Read the straight segments used by the published SVG curves and bands."""
    tokens = iter(TOKEN.findall(path))
    x = y = 0.0
    command = None
    for token in tokens:
        if token.isalpha():
            command = token
            if command in "Zz":
                continue
            token = next(tokens)
        value = float(token)
        previous_x, previous_y = x, y
        if command in ("M", "L", "m", "l"):
            x, y = value, float(next(tokens))
        elif command in ("H", "h"):
            x = value
        elif command in ("V", "v"):
            y = value
        else:
            raise ValueError(f"Unsupported SVG command {command}")
        if command in "mlh":
            x += previous_x
        if command in "mlv":
            y += previous_y
        if command in "Mm":
            command = "l" if command == "m" else "L"
        yield x, y


def affine(value, calibration):
    (a, first), (b, last) = calibration
    return first + (value - a) * (last - first) / (b - a)


def matrix(text):
    if not text or not text.startswith("matrix("):
        raise ValueError(f"Expected an SVG matrix, got {text}")
    a, b, c, d, e, f = map(float, TOKEN.findall(text[7:-1]))
    if b or c or not a or not d:
        raise ValueError("Expected axis-aligned SVG coordinates")
    return a, d, e, f


def svg_series(path, spec):
    root = ElementTree.parse(path).getroot()
    # The anchors and selected paths use the same axes transform. After that
    # transform and viewBox mapping, the two-tick linear calibration is invariant.
    if list(map(float, root.attrib["viewBox"].split())) != spec["view_box"]:
        raise ValueError("SVG viewBox changed")
    parents = {child: parent for parent in root.iter() for child in parent}
    paths = []
    for element in root.iter("{http://www.w3.org/2000/svg}path"):
        style = dict(element.attrib)
        style.update(dict(item.split(":", 1) for item in style.get("style", "").split(";") if ":" in item))
        style.setdefault("clip-path", parents[element].get("clip-path"))
        paths.append(style)

    results = {}
    for series, color in spec["colors"].items():
        curve, = [p for p in paths if p.get("stroke") == color and
                  p.get("stroke-width") == spec["stroke_width"] and p.get("clip-path")]
        band, = [p for p in paths if p.get("fill") == color and
                 float(p.get("fill-opacity", "1")) == .1 and p.get("clip-path")]

        def coordinates(element):
            if matrix(element["transform"]) != tuple(spec["matrix"]):
                raise ValueError("Curve or interval SVG transform changed")
            coordinates_by_step = defaultdict(list)
            for x, y in vertices(element["d"]):
                raw_step = affine(x, spec["x"])
                step = round(raw_step / spec["stride"]) * spec["stride"]
                if abs(raw_step - step) > .1:
                    raise ValueError(f"Off-grid SVG vertex at {raw_step}")
                coordinates_by_step[step].append(round(affine(y, spec["y"]), 2))
            return coordinates_by_step

        band_by_step = coordinates(band)
        rows = []
        for step, values in sorted(coordinates(curve).items()):
            strength, = set(values)
            bounds = band_by_step[step]
            rows.append({"x": step, "y": strength, "lo": min(bounds), "hi": max(bounds)})
        if [p["x"] for p in rows] != list(range(0, spec["end"] + 1, spec["stride"])):
            raise ValueError(f"Unexpected observation grid for {series}")
        if spec.get("verify_marker_anchors"):
            markers = {}
            a, d, e, f = spec["matrix"]
            for element in paths:
                if element.get("stroke") != color or element.get("stroke-width") != "1":
                    continue
                ma, md, mx, my = matrix(element["transform"])
                if [ma, md] != [a, d]:
                    raise ValueError("Unexpected marker transform")
                if mx == e:  # Legend marks have coordinates in the path, not the transform.
                    continue
                step = round(affine((mx - e) / a, spec["x"]))
                markers[step] = affine((my - f) / d, spec["y"])
            if set(markers) != {p["x"] for p in rows} or any(
                abs(markers[p["x"]] - p["y"]) > .1 for p in rows
            ):
                raise ValueError(f"SVG line and observation anchors disagree for {series}")
        results[series] = rows
    return results


def pgx_series(path):
    import pymupdf

    with pymupdf.open(path) as pdf:
        drawings = pdf[7].get_drawings()
    # Go is the third panel. The lower plot boundary clips the first few
    # segments of the center line. The uncut band retains both SE endpoints.
    color = (0.121569, 0.466667, 0.705882)
    band, = [p for p in drawings if p["type"] == "f" and p["fill"] and
             tuple(round(v, 6) for v in p["fill"]) == color and
             283 < p["rect"].x0 < 284 and 150 < p["rect"].y0 < 160]
    edges = defaultdict(set)
    for command, *points in band["items"]:
        if command != "l":
            raise ValueError("Unexpected Pgx band geometry")
        for point in points:
            raw_frames = affine(point.x, ((283.618042, 0), (345.342346, 100_000_000)))
            million = round(raw_frames / 1_000_000)
            if abs(raw_frames - million * 1_000_000) > 5_000:
                raise ValueError(f"Off-grid Pgx vertex at {raw_frames}")
            elo = affine(point.y, ((201.890182, 0), (170.888672, 1000)))
            edges[million].add(round(elo, 2))
    rows = []
    if list(sorted(edges)) != [i * 2_621_440 // 1_000_000 for i in range(41)]:
        raise ValueError("Pgx x coordinates do not match truncated millions every ten iterations")
    for i, (million, values) in enumerate(sorted(edges.items())):
        if len(values) > 2:
            raise ValueError(f"Unexpected Pgx band at {million}M frames")
        low, high = min(values), max(values)
        rows.append({"x": million, "frames": i * 2_621_440, "y": round((low + high) / 2, 2), "lo": low, "hi": high})
    return {"pgx-go": rows}


def pytorch_series(training, evaluations):
    with training.open(newline="", encoding="utf-8") as stream:
        budgets = {int(row["training_steps"]): row for row in csv.DictReader(stream)}
    with evaluations.open(newline="", encoding="utf-8") as stream:
        rows = []
        for row in csv.DictReader(stream):
            step = int(row["training_steps"])
            budget = budgets[step]
            rows.append({"x": step, "y": float(row["black_elo_rating"]),
                         "positions": int(budget["total_samples"]), "games": int(budget["total_games"])})
    return {"pytorch-az": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="directory for the original SVG, PDF and CSV sources")
    parser.add_argument("--download", action="store_true", help="download the pinned public inputs")
    parser.add_argument("--output", type=Path, default=HERE / "points.json")
    args = parser.parse_args()
    index = json.loads((HERE / "benchmarks.json").read_text(encoding="utf-8"))
    args.sources.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in index["inputs"].items():
        path = args.sources / name
        if args.download:
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source SHA-256 changed for {name}")
    results = {}
    for name, calibration in index["svg"].items():
        results.update(svg_series(args.sources / name, calibration))
    results.update(pytorch_series(args.sources / "training.csv", args.sources / "evaluation.csv"))
    results.update(pgx_series(args.sources / "pgx.pdf"))
    rows = [f"  {json.dumps(key)}: [\n" + ",\n".join(
        "    " + json.dumps(point, separators=(",", ":")) for point in points) + "\n  ]"
            for key, points in sorted(results.items())]
    args.output.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
