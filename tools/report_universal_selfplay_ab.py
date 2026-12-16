"""Read-only comparison of completed frozen datasets with exact scientific digests."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def evidence(root):
    timing = json.loads((root / "metrics/queue-g0001.json").read_text())
    fields = ("actor_sha256", "seed", "komi", "simulations", "planned_games", "board_size", "referee")
    workload = {key: timing[key] for key in fields}
    if (timing["resumed"] or timing["valid_games"] != timing["planned_games"]
            or timing["valid_games"] != 384 or workload["simulations"] != 512):
        raise ValueError("Expected a complete unresumed 384-game MCTS512 condition")
    games = {}
    technical = 0
    for path in sorted((root / "replay").glob("shard-g0001-*.pt")):
        shard = torch.load(path, map_location="cpu", weights_only=True)
        technical += sum(bool(row["technical"]) or not row["formal"] for row in shard["detail"]["records"])
        if len(shard["games"]) != len(shard["action_traces"]):
            raise ValueError("Incomplete replay traces")
        for game, trace in zip(shard["games"], shard["action_traces"]):
            ident = game["game_id"]
            if (ident in games or game["komi"] != workload["komi"]
                    or game["actor_artifact"] != workload["actor_sha256"]):
                raise ValueError("Duplicate game, actor, or komi drift")
            digest = hashlib.sha256()
            digest.update(json.dumps(trace, separators=(",", ":")).encode())
            for key, tensor in sorted(game.items()):
                digest.update(key.encode() + b"\0")
                if torch.is_tensor(tensor):
                    digest.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
                    digest.update(tensor.detach().contiguous().numpy().tobytes())
                else:
                    digest.update(json.dumps(tensor, sort_keys=True).encode())
            games[ident] = digest.hexdigest()
    seeds = timing["game_seeds"]
    if len(games) != 384 or set(games) != set(seeds):
        raise ValueError("Incomplete recorded identities or seeds")
    return workload, seeds, games, timing, technical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="completed dataset lineage roots")
    args = parser.parse_args()
    control = None
    for root in args.runs:
        workload, seeds, games, timing, technical = evidence(root)
        if control is None:
            control = workload, seeds, games
        if workload != control[0]:
            raise ValueError("Workload differs from first run")
        common = games.keys() & control[2].keys()
        output = {
            "run": str(root), "workload": workload,
            "ids_match": seeds.keys() == control[1].keys(),
            "seeds_match": seeds == control[1],
            "shared_ids": len(common),
            "different_scientific_digests": sum(games[key] != control[2][key] for key in common),
            "technical_games": technical,
            **{k: timing[k] for k in ("last_valid_seconds", "games_per_hour", "tail_seconds",
                                      "idle_slot_seconds", "gpu_batch_cap", "active_limit", "engine_calls")},
        }
        print(json.dumps(output))


if __name__ == "__main__":
    main()
