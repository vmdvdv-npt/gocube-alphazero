"""Read completed Arena outputs; no compute, writes, or launch capability."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def evidence(root, vary=()):
    manifest = json.loads((root / "manifest.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if (summary["games"], summary["valid_games"], summary["technical_games"]) != (192, 192, 0):
        raise ValueError(f"Not an all-valid 192-game arena: {root}")
    starts = {}
    trajectories = {}
    pairs = defaultdict(list)
    for line in (root / "games.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["game_id"]
        if key in starts or row["technical_termination"]:
            raise ValueError(f"Duplicate or technical game: {key}")
        pair = row["pair_id"]
        start = (row["start_id"], row["start_trace"], row["start_state"])
        starts[key] = (pair, start, row["candidate_black"])
        pairs[pair].append((start, row["candidate_black"]))
        trajectories[key] = (
            [move["action"] for move in row["action_trace"]],
            row["final_board"], row["mapped_result"], row["margin_black"],
        )
    if len(starts) != 192 or len(pairs) != 96 or any(
            len(p) != 2 or p[0][0] != p[1][0] or {p[0][1], p[1][1]} != {True, False}
            for p in pairs.values()):
        raise ValueError("Incomplete or inconsistent paired starts")
    inputs = [manifest["master_seed"], summary["candidate_artifact_sha256"],
              summary["reference_artifact_sha256"], summary["scientific_contract"], starts]
    execution = dict(summary["execution"])
    mode = {key: execution.pop(key, False) for key in ("cuda_graphs", "inference_batch_rows", *vary)}
    # #328 baseline summaries predate these opt-in settings.
    for flag in ("prefetch_batches", "prefetch_h2d"):
        if flag not in vary:
            execution.setdefault(flag, False)
    telemetry = summary["telemetry"]
    inference = telemetry["inference"]
    performance = {**mode, "wld": summary["W/L/D"], **telemetry["throughput_phases"],
                   "gpu": telemetry["gpu"], "timing": telemetry["inference_timing_split"],
                   "batch_histogram": inference["batch_histogram_by_model"],
                   "graph_outcomes": inference["cuda_graph_outcomes_by_model_and_rows"],
                   "graph_replays": inference["cuda_graph_replays"]}
    return inputs, execution, trajectories, performance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vary", action="append", default=[], choices=("prefetch_batches", "prefetch_h2d"))
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    control = None
    for directory in args.directories:
        data = evidence(directory, args.vary)
        control = control or data
        if data[:2] != control[:2]:
            raise ValueError(f"Non-equivalent workload or execution settings: {directory}")
        _, _, traces, stats = data
        deltas = [key for key, trace in traces.items() if control[2][key] != trace]
        print(json.dumps({"run": str(directory), "different_trajectories_vs_first": len(deltas), **stats}))


if __name__ == "__main__":
    main()
