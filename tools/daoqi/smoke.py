#!/usr/bin/env python3
"""Run one isolated Daoqi analysis query; no evaluation files are created."""
import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(9, 16), default=9)
    parser.add_argument("--visits", type=int, default=1)
    parser.add_argument("--max-time", type=float, default=10)
    args = parser.parse_args()
    if args.visits < 1 or args.max_time <= 0:
        parser.error("visits and max-time must be positive")
    query = {
        "id": "smoke", "moves": [], "boardXSize": args.size, "boardYSize": args.size,
        "rules": {"ko": "POSITIONAL", "scoring": "AREA", "tax": "NONE", "suicide": False},
        "komi": 1.5, "maxVisits": args.visits, "includePolicy": True, "includeOwnership": True,
    }
    with tempfile.TemporaryDirectory(prefix="daoqi-smoke-") as tmp:
        override = (f"numAnalysisThreads=1,numSearchThreadsPerAnalysisThread=1,nnMaxBatchSize=1,"
                    f"maxBoardSizeForNNBuffer={args.size},requireMaxBoardSize=true,"
                    f"maxTime={args.max_time},logDir={tmp}")
        command = [str(args.engine.resolve()), "analysis", "-model", str(args.model.resolve()),
                   "-config", str(args.config.resolve()), "-override-config", override]
        started = time.monotonic()
        result = subprocess.run(command, input=json.dumps(query) + "\n", text=True,
                                capture_output=True, timeout=args.max_time + 60, check=True)
        elapsed = time.monotonic() - started
    response = json.loads(result.stdout)
    if response.get("id") != "smoke" or "error" in response:
        raise ValueError(f"Unexpected engine response: {response}")
    for key, size in (("policy", args.size ** 2 + 1), ("ownership", args.size ** 2)):
        values = response[key]
        if len(values) != size or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Invalid {key} size or non-finite values")
    print(json.dumps({"board": args.size, "requested_visits": args.visits,
                      "actual_visits": response["rootInfo"]["visits"],
                      "policy_length": len(response["policy"]),
                      "ownership_length": len(response["ownership"]),
                      "wall_seconds_including_startup": round(elapsed, 3)}))


if __name__ == "__main__":
    main()
