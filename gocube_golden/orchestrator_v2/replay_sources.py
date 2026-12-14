"""Pinned independent replay panels for the ordinary V5 learner."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

import torch

from .. import golden2, multi_value
from ..artifact_catalog import ArtifactCatalog, sha256_file
from ..torus9_adaptation import validate_game
from .board_mix import BOARDS, BoardMix, allocate


def condition(source):
    board = replace(BOARDS[str(source["board_size"])], komi=source["komi"])
    multi_value.check_condition(board.width, board.komi)
    referee = golden2.referee_contract(board.komi) if source["target"] == "golden-2" else None
    return board, board.target_fingerprint(referee)


def quotas(spec, updates):
    weights = {"online": spec["online"]}
    for source in spec["datasets"]:
        if source["id"] in weights:
            raise ValueError("Duplicate replay source")
        weights[source["id"]] = source["weight"]
    return allocate(weights, updates, 1, tie_break=str)


def normalize(raw, updates):
    from .operator_job import _object, _integer, _name, _board_size
    spec = _object(raw, {"online", "datasets"}, "replay_sources")
    _integer(spec.get("online"), "online weight")
    if not isinstance(spec.get("datasets"), list) or not spec["datasets"]:
        raise ValueError("Expected independent replay datasets")
    seen = set()
    for source in spec["datasets"]:
        keys = {"id", "weight", "topology", "lineage_id", "board_size", "komi", "target", "shards"}
        if set(_object(source, keys, "dataset")) != keys:
            raise ValueError("Incomplete replay source")
        _name(source["id"], "dataset id")
        _name(source["lineage_id"], "dataset owner")
        _integer(source["weight"], "dataset weight")
        _board_size(source["board_size"])
        if (source["topology"] not in {b.name for b in BOARDS.values()}
                or source["target"] not in ("historical", "golden-2")
                or type(source["komi"]) not in (int, float)
                or (source["target"] == "historical" and source["komi"] != 1.5)):
            raise ValueError("Unsupported replay contract")
        condition(source)
        if not isinstance(source["shards"], list) or not source["shards"]:
            raise ValueError("Empty replay source")
        for shard in source["shards"]:
            _object(shard, {"path", "sha256"}, "replay shard")
            if not isinstance(shard.get("path"), str):
                raise ValueError("Invalid replay path")
            path = Path(shard.get("path", ""))
            sha = shard.get("sha256")
            if (path.is_absolute() or ".." in path.parts or path.suffix != ".pt"
                    or not re.fullmatch(r"sha256:[a-f0-9]{64}", str(sha)) or sha in seen):
                raise ValueError("Invalid or duplicate replay shard")
            seen.add(sha)
    quotas(spec, updates)
    return spec


def references(runs, source):
    base = Path(runs).resolve() / source["topology"]
    owners = [(base / folder / source["lineage_id"], status)
              for folder, status in (("active", "ACTIVE"), ("archive", "ARCHIVED"))
              if (base / folder / source["lineage_id"]).is_dir()]
    if len(owners) != 1:
        raise ValueError("Missing or ambiguous replay owner")
    root, status = owners[0]
    manifest = json.loads((root / "manifest.json").read_text())
    if (root.resolve() != root or manifest.get("status") != status
            or any(source[k] != manifest.get(k) for k in ("lineage_id", "topology"))):
        raise ValueError("Replay manifest mismatch")
    catalog_path = root / "runtime/artifact-catalog.json"
    catalog = ArtifactCatalog.load(catalog_path, root=root) if catalog_path.exists() else None
    for shard in source["shards"]:
        path = root / shard["path"]
        if path.resolve() != path or not path.is_file():
            raise ValueError("Missing or unsafe replay shard")
        if catalog and (catalog.payload["lineage_id"] != source["lineage_id"]
                        or catalog.identity(shard["path"])["sha256"] != shard["sha256"]):
            raise ValueError("Replay catalog mismatch")
        yield path, shard["sha256"]


def load_sources(spec, runs, online, validation):
    from ..torus9_five_channel_training import OrdinaryReplayWindow
    ids, trajectories = set(), set()

    def admit(game):
        # Do not let a renamed copy of a game cross the split either.
        key = game["game_id"]
        digest = (game.get("komi", 1.5), hashlib.sha256(
            game["observation"].contiguous().numpy().tobytes()).digest())
        if not isinstance(key, str) or not key or key in ids or digest in trajectories:
            raise ValueError("Duplicate replay game or train/validation overlap")
        ids.add(key)
        trajectories.add(digest)

    for window in (online, validation):
        for game in window:
            admit(game)
    panels = {}
    for source in spec["datasets"]:
        board, contract = condition(source)
        splits = {"train": [], "validation": []}
        unsplit = []
        for path, sha in references(runs, source):
            if sha256_file(path) != sha:
                raise ValueError("Replay SHA mismatch")
            raw = torch.load(path, map_location="cpu", weights_only=True)
            if "metadata" in raw and "detail" in raw:
                meta = raw["metadata"]
                if meta["batch_komi"] != board.komi or meta["board_size"] != board.width:
                    raise ValueError("Collection condition mismatch")
                actor = (meta.get("external_player") or {}).get("weights", {}).get("sha256")
            else:
                if raw["contract"] != contract or raw.get("komi", board.komi) != board.komi:
                    raise ValueError("Replay source contract mismatch")
                actor = raw["actor_hash"]
            for game in raw["games"]:
                validate_game(game, board=board, contract=contract)
                if actor and game["actor_hash"] != actor:
                    raise ValueError("Replay source actor mismatch")
                admit(game)
                if "split" not in game:
                    unsplit.append(game)
                elif game["split"] in splits:
                    splits[game["split"]].append(game)
                else:
                    raise ValueError("Unknown replay split")
        if unsplit:
            unsplit.sort(key=lambda g: hashlib.sha256(g["game_id"].encode()).digest())
            held = max(1, len(unsplit) // 8)
            splits["validation"].extend(unsplit[:held])
            splits["train"].extend(unsplit[held:])
        if not all(splits.values()):
            raise ValueError("Each replay source needs disjoint train and validation games")
        panels[source["id"]] = (board, OrdinaryReplayWindow.from_games(splits["train"]),
                                OrdinaryReplayWindow.from_games(splits["validation"]))
    return panels


def allocation(spec, updates, mix):
    counts = quotas(spec, updates)
    if mix:
        mix = replace(mix, updates=allocate(mix.updates, counts["online"], 1, tie_break=str))
    return counts, mix


def schedule(spec, updates, mix):
    counts, mix = allocation(spec, updates, mix)
    sources = BoardMix({}, counts)
    online = iter(mix.schedule()) if mix else None
    return [(name, next(online) if online and name == "online" else None) for name in sources.schedule()]
