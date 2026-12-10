"""Command-line interface for rebuilding and updating the Torus9 history."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .catalog import CURRENT, REFERENCE, load, save


def main(argv=None, *, repo: Path | None = None):
    repo = repo or Path(__file__).resolve().parents[1]
    docs = repo / "docs/torus9-history"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("update", "rebuild", "report"))
    parser.add_argument("--runs", type=Path, default=repo / "runs", help="root of the existing runs tree")
    parser.add_argument("--evaluations", type=Path, action="append", default=[], help="additional existing Arena directory")
    parser.add_argument("--catalog", type=Path, default=docs / "catalog.json")
    parser.add_argument("--output", type=Path, default=docs / "report.html")
    parser.add_argument("--lineage", default=CURRENT)
    parser.add_argument("--reference", default=REFERENCE, help="fixed-reference lineage/checkpoint for the recent view")
    args = parser.parse_args(argv)
    if args.action == "rebuild" and args.catalog.exists():
        parser.error("rebuild requires a new --catalog path. Use update to retain previously recovered records.")
    if args.action == "report" and not args.catalog.is_file():
        parser.error("report requires an existing --catalog")
    # Guard against accidental writes into the artifact namespaces.
    runs = args.runs.resolve()
    protected = [runs, *(path.resolve() for path in args.evaluations)]
    if args.catalog.resolve() == args.output.resolve() or any(
        path.resolve().is_relative_to(root) for path in (args.catalog, args.output) for root in protected
    ):
        parser.error("catalog and report must be distinct files outside artifact roots")
    data = load(args.catalog)
    if args.action != "report":
        from .collect import ingest

        for warning in ingest(data, runs, repo, args.evaluations):
            print(warning, file=sys.stderr)
        save(args.catalog, data)
    from .report import render

    render(data, args.output, args.lineage, args.reference, benchmarks=docs / "external")
    print(f'{len(data["checkpoints"])} checkpoints, {len(data["arenas"])} Arena records → {args.output}')


if __name__ == "__main__":
    main()
