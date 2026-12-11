"""Reconstruct the same fixed dataset from registered, unmodified learner shards."""
from __future__ import annotations

import hashlib
import json

import torch

from ..process_supervision import atomic_write_json
from ..provenance import sha256_fingerprint
from ..torus9_five_channel_training import OrdinaryReplayWindow, read_replay_shard, validate_game
from .scratch_job import check_contract, owned, source_record


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"immutable artifact differs: {path}")
    else:
        atomic_write_json(path, value, strict=True)


def membership(ids, split):
    # Rank independent of shard order, Python hash randomization and model seed.
    def key(game_id):
        return hashlib.sha256(f"{split['seed']}:{game_id}".encode()).digest()

    ordered = sorted(ids, key=key)
    n = len(ordered)
    if n < 3:
        raise ValueError("need at least three unique games")
    train = min(n - 2, max(1, round(n * split["train"])))
    end = min(n - 1, train + max(1, round(n * split["validation"])))
    return {"train": ordered[:train], "validation": ordered[train:end], "test": ordered[end:]}


def registered_shards(plan, resolver):
    seen = set()
    sources = plan["sources"]
    for source in sources:
        ref = source["checkpoint"]
        if source_record(resolver, ref["lineage_id"], ref["generation"]) != source:
            raise ValueError("registered replay changed after preflight")
        owner = resolver.checkpoint(ref).owner_root
        for shard in source["shards"]:
            sha = shard["sha256"]
            if sha in seen:
                continue
            seen.add(sha)
            raw = read_replay_shard(owned(owner, shard["path"]), sha)
            check_contract(raw)
            if raw["generation"] != ref["generation"]:
                raise ValueError("historical generation or scoring mismatch")
            yield source, sha, raw


def checked_id(game, raw, source):
    check_contract(game)
    validate_game(game)
    key = game["game_id"]
    if (not isinstance(key, str) or not key or game["actor_hash"] != raw["actor_hash"]
            or game["actor_artifact"] != source["actor"]["sha256"]):
        raise ValueError("incompatible game provenance")
    return key


def prepare(plan, resolver, root, mark):
    games, origins = {}, {}
    excluded = duplicates = 0
    sources = plan["sources"]
    count = sum(len(s["shards"]) for s in sources)
    for done, (source, sha, raw) in enumerate(registered_shards(plan, resolver), 1):
        for index, game in enumerate(raw["games"]):
            if game.get("technical_termination") or game.get("technical"):
                excluded += 1
                continue
            key = checked_id(game, raw, source)
            if key in games:
                previous = games[key]
                if (game["actor_artifact"] != previous["actor_artifact"]
                        or any(not torch.equal(game[k], previous[k]) for k in
                               ("observation", "pi", "z", "ownership", "score", "legal", "visits"))):
                    raise ValueError("conflicting duplicate game")
                duplicates += 1
                continue
            games[key] = game
            origins[key] = [sha, index, len(game["score"])]
        mark("preparation", done, count)
    split = plan["offline_scratch"]["split"]
    groups = membership(games, split)
    windows = {k: OrdinaryReplayWindow.from_games(games[i] for i in ids) for k, ids in groups.items()}
    dataset_sha = sha256_fingerprint({"sources": sources, "games": origins})
    partition = {"dataset_fingerprint": dataset_sha, "split": split, "membership": groups}
    summary = {"dataset_fingerprint": dataset_sha, "split_fingerprint": sha256_fingerprint(partition),
               "games": len(games), "positions": sum(w.positions for w in windows.values()),
               "split_counts": {k: {"games": len(w), "positions": w.positions} for k, w in windows.items()},
               "technical_excluded": excluded, "duplicates": duplicates,
               "missing_generations": plan["missing_generations"]}
    immutable_json(root / "dataset.json", {**summary, "sources": sources, "origins": origins})
    immutable_json(root / "split.json", {**partition, "split_fingerprint": summary["split_fingerprint"]})
    return windows, summary
