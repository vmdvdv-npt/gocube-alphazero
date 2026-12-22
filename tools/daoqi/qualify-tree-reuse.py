"""Limited real-GPU qualification; never publishes learner replay."""
import argparse
from pathlib import Path
import json

from gocube_golden.orchestrator_v2.daoqi_collection import NoisyCollectionOptions
from gocube_golden.state import PASS
from tools.arena_daoqi import DaoqiAnalysis, DaoqiPlayer, DaoqiPlayerError


def qualify(installation, log_dir):
    opts = NoisyCollectionOptions(installation, visits=256, capacity=2, analysis_workers=2,
                                  timeout_seconds=180, board_size=16, tree_reuse=True)
    player = DaoqiPlayer.resolve(opts)
    analysis = DaoqiAnalysis(player, log_dir, komi=3.5, targets=True)
    traces = [[], []]
    inherited = [[], []]
    try:
        analysis.start()
        for turn in range(8):
            pending = [analysis.submit(f"{slot}:{turn}", trace, slot=slot)
                       for slot, trace in enumerate(traces)]
            for slot, future in enumerate(pending):
                counts, carried = future.result(timeout=190)
                assert sum(counts) == 255 and 0 <= carried < 256
                inherited[slot].append(carried)
                move = max(range(len(counts)), key=counts.__getitem__)
                traces[slot].append(PASS if move == 256 else move)
        assert all(row[0] == 0 and any(n > 1 for n in row[1:]) for row in inherited)
        # A history from the wrong turn is rejected, never silently reset.
        try:
            analysis.submit("stale", traces[0][:-1], slot=0).result(timeout=190)
        except DaoqiPlayerError as exc:
            assert "nonconsecutive" in str(exc)
        else:
            raise AssertionError("stale session request was accepted")
        return {"inherited_root_visits": inherited, "moves": traces,
                "weights": player.artifact_sha256, "binary_sha": player.executable_sha256}
    finally:
        analysis.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installation", type=Path)
    parser.add_argument("log_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(qualify(args.installation.resolve(), args.log_dir.resolve()), indent=2))
