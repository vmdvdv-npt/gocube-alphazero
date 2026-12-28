"""Pinned independent replay panels for the ordinary V5 learner."""
from dataclasses import replace
from bisect import bisect_left, bisect_right
from functools import cached_property, lru_cache
from itertools import accumulate, groupby
import os
import random
import hashlib
import json
from pathlib import Path
import re

import torch

from .. import golden2, multi_value
from ..artifact_catalog import ArtifactCatalog, sha256_file
from ..torus9_adaptation import validate_game
from ..torus9_five_channel_training import OrdinaryReplayWindow
from ..process_supervision import atomic_write_json
from ..provenance import sha256_fingerprint
from .board_mix import BOARDS, BoardMix, allocate


def condition(source):
    board = replace(BOARDS[str(source["board_size"])], komi=source["komi"])
    multi_value.check_condition(board.width, board.komi)
    referee = golden2.referee_contract(board.komi) if source["target"] == "golden-2" else None
    return board, board.target_fingerprint(referee)


def quotas(spec, updates):
    weights = {"online": spec["online"]} if spec["online"] else {}
    for source in spec["datasets"]:
        if source["id"] == "online" or source["id"] in weights:
            raise ValueError("Duplicate replay source")
        weights[source["id"]] = source["weight"]
    return allocate(weights, updates, 1, tie_break=str)


def normalize(raw, updates, *, offline=False):
    from .operator_job import _object, _integer, _name, _board_size
    spec = _object(raw, {"online", "datasets"}, "replay_sources")
    if offline:
        if _integer(spec.setdefault("online", 0), "online weight", minimum=0) != 0:
            raise ValueError("offline_scratch requires online=0")
    else:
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
    if updates is not None:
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
    if manifest.get("experiment", {}).get("arm") == "stopped-replay":
        state = root / "runtime/state.json"
        if not state.is_file() or json.loads(state.read_text()).get("state") != "COMPLETED":
            raise ValueError("Stopped replay export is not published")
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


class ShardReader:
    """Two hot shards, plus bounded reuse of immutable CPU mappings.

    The outer LRU avoids stat per row. Its misses still run the original
    stamp and SHA checks before consulting the longer-lived mapped objects.
    """
    def __init__(self, *, mapped_bytes=0):
        # Wrap a separate callable so the LRU cannot keep its owner alive.
        self.store = _ShardStore(mapped_bytes)
        self.open = lru_cache(maxsize=2)(self.store)


class _ShardStore:
    def __init__(self, mapped_bytes):
        self.remaining = mapped_bytes
        self.mapped = {}
        self.verified = {}

    def __call__(self, path, sha):
        stat = path.stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self.verified.get((path, sha)) != stamp:
            if sha256_file(path) != sha:
                raise ValueError("Replay SHA mismatch")
            self.verified[path, sha] = stamp
        key = (path, sha)
        entry = self.mapped.get(key)
        if entry is not None and entry[0] == stamp:
            return entry[1]
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if entry is not None:
            # Same content pinned by SHA, new inode or timestamps.
            self.remaining += entry[0][2]
            del self.mapped[key]
        if len(self.mapped) < 256 and stat.st_size <= self.remaining:
            self.mapped[key] = (stamp, raw)
            self.remaining -= stat.st_size
        return raw


def mapping_budget():
    # File-backed pages are reclaimable. Reserve headroom for tensor metadata,
    # the model, and other processes. Unknown host capacity keeps streaming.
    try:
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return 0
    # Host memory may substantially exceed the worker's container limit.
    for group, limit, used in (
            ("/sys/fs/cgroup", "memory.max", "memory.current"),
            ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes")):
        cap = Path(group) / limit
        if cap.exists():
            try:
                maximum = cap.read_text().strip()
                if maximum != "max":
                    free = min(free, int(maximum) - int((Path(group) / used).read_text()))
            except (OSError, ValueError):
                return 0
    return max(0, min(8 << 30, free // 4))


class IndexedGames:
    def __init__(self, reader, rows, board, contract):
        self.reader, self.rows = reader, rows
        self.board, self.contract = board, contract

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, sha, offset, key, positions = self.rows[index]
        game = self.reader.open(path, sha)["games"][offset]
        if (game["game_id"] != key or len(game["score"]) != positions
                or game["contract"] != self.contract or game.get("komi", 1.5) != self.board.komi):
            raise ValueError("Indexed replay game identity drift")
        return game


class IndexedWindow(OrdinaryReplayWindow):
    """The ordinary position sampler can address games without a tensor scan."""
    @property
    def contracts(self):
        return frozenset([self.games.contract])

    @property
    def explicit_komi(self):
        return frozenset([self.games.board.komi])

    @property
    def strata(self):
        return ()

    @cached_property
    def shard_ranges(self):
        ranges, ends = [], []
        start = 0
        for _, group in groupby(self.games.rows, key=lambda row: row[1]):
            end = start + sum(1 for _ in group)
            ranges.append((start, end))
            ends.append(self.cumulative[end - 1] if self.eligible is None else
                        bisect_left(self.eligible, self.cumulative[end - 1]))
            start = end
        return ranges, ends

    def for_update(self, seed, update):
        # Probability of a shard is proportional to its eligible positions.
        # The ordinary sampler then draws uniformly inside that shard.
        ranges, ends = self.shard_ranges
        rng = random.Random(f"replay-shard-v1/{seed}/{update}")
        start, end = ranges[bisect_right(ends, rng.randrange(self.positions))]
        window = OrdinaryReplayWindow.from_games(self[i] for i in range(start, end))
        if self.eligible is None:
            return window
        lower = self.cumulative[start - 1] if start else 0
        upper = self.cumulative[end - 1]
        eligible = tuple(i - lower for i in self.eligible[bisect_left(self.eligible, lower):
                                                          bisect_left(self.eligible, upper)])
        return replace(window, eligible=eligible, positions=len(eligible))

    @classmethod
    def build(cls, reader, rows, board, contract, required_new_simulations=None):
        cumulative = tuple(accumulate(row[-1] for row in rows))
        games = IndexedGames(reader, rows, board, contract)
        if required_new_simulations is None:
            return cls(games, cumulative, cumulative[-1])
        eligible = []
        for index, game in enumerate(games):
            budget = game.get("new_simulations")
            if not isinstance(budget, torch.Tensor) or budget.dtype != torch.long or budget.shape != game["score"].shape:
                raise ValueError("Replay game lacks aligned new_simulations")
            offset = cumulative[index - 1] if index else 0
            eligible.extend(offset + i for i in (budget == required_new_simulations).nonzero().flatten().tolist())
        if not eligible:
            raise ValueError("No eligible replay positions in a source split")
        return cls(games, cumulative, len(eligible), tuple(eligible))


def _trajectory(game):
    return hashlib.sha256(game["observation"].contiguous().numpy().tobytes()).hexdigest()


HISTORICAL_DEDUP_MAX_ROWS = 3
HISTORICAL_DEDUP_POLICY = "first-in-pinned-order-v1"


def check_historical_dedup_sources(spec):
    if (spec.get("online", 0) != 0 or not spec.get("datasets")
            or any(s["target"] != "historical" or s["board_size"] != 9 or s["komi"] != 1.5
                   for s in spec["datasets"])):
        raise ValueError("Duplicate trajectory filtering requires historical offline Torus9 sources")


def _index(reader, path, sha, board, contract, cache, *, technical_ids=False):
    # A generation child can reuse verified offsets without decoding every tensor.
    # The first actual access in each worker still verifies the shard SHA.
    token = sha256_fingerprint(["v5-index-v1-technical-ids" if technical_ids else "v5-index-v1",
                               sha, contract])
    if cache is not None:
        index = cache / (token.split(":")[1] + ".json")
        if index.is_file():
            saved = json.loads(index.read_text())
            if saved["digest"] != sha256_fingerprint([token, saved["rows"]]):
                raise ValueError("Replay index integrity mismatch")
            return saved["rows"]
    raw = reader.open(path, sha)
    if "metadata" in raw and "detail" in raw:
        meta = raw["metadata"]
        if meta["batch_komi"] != board.komi or meta["board_size"] != board.width:
            raise ValueError("Collection condition mismatch")
        actor = (meta.get("external_player") or {}).get("weights", {}).get("sha256")
    else:
        if raw["contract"] != contract or raw.get("komi", board.komi) != board.komi:
            raise ValueError("Replay source contract mismatch")
        actor = raw["actor_hash"]
    rows = []
    for offset, game in enumerate(raw["games"]):
        if game.get("technical_termination") or game.get("technical"):
            # Never train on technical records. In the opt-in historical filter
            # also retain any known ID for the independent duplicate-ID gate.
            if technical_ids and "game_id" in game:
                rows.append([offset, game["game_id"], 0, None, None])
            continue
        validate_game(game, board=board, contract=contract)
        if actor and game["actor_hash"] != actor:
            raise ValueError("Replay source actor mismatch")
        rows.append([offset, game["game_id"], len(game["score"]), game.get("split"), _trajectory(game)])
    if cache is not None:
        atomic_write_json(index, {"rows": rows, "digest": sha256_fingerprint([token, rows])}, strict=True)
    return rows


def _partition(rows, split):
    from .scratch_data import membership
    groups = {"train": [], "validation": []}
    if split:
        groups["test"] = []
    unsplit = []
    for row, label in rows:
        if label is None:
            unsplit.append(row)
        elif label in groups:
            groups[label].append(row)
        elif label != "test":
            raise ValueError("Unknown replay split")
    if split:
        # Preserve supplied holdouts. Only unassigned games and train games
        # can contribute to missing holdouts. Never promote validation/test.
        if unsplit and len(unsplit) >= 3:
            by_id = {row[3]: row for row in unsplit}
            for key, ids in membership(by_id, split).items():
                groups[key].extend(by_id[i] for i in ids)
        else:
            groups["train"].extend(unsplit)
        for label in ("validation", "test"):
            if not groups[label]:
                pool = groups["train"]
                pool.sort(key=lambda row: hashlib.sha256(f"{split['seed']}:{row[3]}".encode()).digest())
                count = max(1, round(len(pool) * split[label]))
                groups[label], groups["train"] = pool[:count], pool[count:]
    elif unsplit:
        unsplit.sort(key=lambda row: hashlib.sha256(row[3].encode()).digest())
        held = max(1, len(unsplit) // 8)
        groups["validation"].extend(unsplit[:held])
        groups["train"].extend(unsplit[held:])
    if not all(groups.values()):
        raise ValueError("Each replay source needs nonempty disjoint splits")
    return groups


def _empty_board_pass_pass(reader, path, sha, offset, length):
    """Exclude only a verified two-pass empty-board game, not a short sample."""
    if length > 2:
        return False
    from ..state import PASS
    raw = reader.open(path, sha)
    traces = raw.get("action_traces")
    if traces is None:
        return False
    if len(traces) != len(raw["games"]):
        raise ValueError("Replay action trace alignment mismatch")
    # The first two channels are the current player's and opponent's stones.
    return (tuple(traces[offset]) == (PASS, PASS)
            and not bool(raw["games"][offset]["observation"][:, :2].any()))


def load_sources(spec, runs, online, validation, *, cache=None, split=None, mark=None,
                 empty_pass_pass_audit=None, mapped_bytes=0, required_new_simulations=None,
                 historical_dedup_audit=None):
    ids, trajectories = set(), set()
    reader = ShardReader(mapped_bytes=mapped_bytes)
    if empty_pass_pass_audit is not None and (split is None or online or validation):
        raise ValueError("Empty-board pass-pass filtering requires independent offline replay")

    if historical_dedup_audit is not None:
        if split is None or online or validation:
            raise ValueError("Duplicate trajectory filtering requires independent offline replay")
        check_historical_dedup_sources(spec)

    def admit(key, komi, digest, *, excluded=False, length=None):
        # Game IDs are unique independently of whether the input is admitted.
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError("Duplicate replay game or train/validation overlap")
        ids.add(key)
        if not excluded:
            if (komi, digest) in trajectories:
                if (historical_dedup_audit is not None and length is not None
                        and 0 < length <= HISTORICAL_DEDUP_MAX_ROWS):
                    return False
                raise ValueError("Duplicate replay game or train/validation overlap")
            trajectories.add((komi, digest))
        return not excluded

    for window in (online, validation):
        for game in window:
            admit(game["game_id"], game.get("komi", 1.5), _trajectory(game))
    panels = {}
    total = sum(len(source["shards"]) for source in spec["datasets"])
    done = 0
    for source in spec["datasets"]:
        board, contract = condition(source)
        rows = []
        if empty_pass_pass_audit is not None:
            audit = empty_pass_pass_audit.setdefault(source["id"], {"games": 0, "positions": 0})
        if historical_dedup_audit is not None:
            dedup = historical_dedup_audit.setdefault(source["id"], {"games": 0, "positions": 0})
        for path, sha in references(runs, source):
            index = _index(reader, path, sha, board, contract, cache,
                           technical_ids=True) if historical_dedup_audit is not None else _index(
                               reader, path, sha, board, contract, cache)
            for offset, key, length, label, digest in index:
                if historical_dedup_audit is not None:
                    if digest is None:
                        admit(key, board.komi, digest, excluded=True)
                        continue
                    if label not in (None, "train", "validation", "test"):
                        raise ValueError("Unknown replay split")
                excluded = (empty_pass_pass_audit is not None
                            and _empty_board_pass_pass(reader, path, sha, offset, length))
                admitted = admit(key, board.komi, digest, excluded=excluded, length=length)
                if excluded:
                    audit["games"] += 1
                    audit["positions"] += length
                elif not admitted:
                    dedup["games"] += 1
                    dedup["positions"] += length
                else:
                    rows.append(((path, sha, offset, key, length), label))
            done += 1
            if mark:
                mark("replay-index", done, total)
        groups = _partition(rows, split)
        panels[source["id"]] = (board, *(IndexedWindow.build(reader, sorted(group), board, contract, required_new_simulations)
                                          for group in groups.values()))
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


def prepare_offline(plan, resolver, root, mark, *, reuse=True):
    from .scratch_data import immutable_json
    spec = plan["replay_sources"]
    split = plan["offline_scratch"]["split"]
    excluded = {} if plan["offline_scratch"].get("exclude_empty_board_pass_pass", False) else None
    historical_dedup = {} if plan["offline_scratch"].get("exclude_duplicate_historical_trajectories", False) else None
    budget_filter = plan["offline_scratch"].get("required_new_simulations")
    panels = load_sources(spec, resolver.runs_root, (), (), split=split, mark=mark,
                          cache=root / "runtime/replay-index" if root else None,
                          empty_pass_pass_audit=excluded, mapped_bytes=mapping_budget() if reuse else 0,
                          required_new_simulations=budget_filter, historical_dedup_audit=historical_dedup)
    names = ("train", "validation", "test")
    groups = {name: {} for name in names}
    counts = {}
    for source, (_, *windows) in panels.items():
        counts[source] = {}
        for name, window in zip(names, windows):
            groups[name][source] = [row[3] for row in window.games.rows]
            counts[source][name] = {"games": len(window), "positions": window.positions}
    totals = {name: {key: sum(c[name][key] for c in counts.values()) for key in ("games", "positions")}
              for name in names}
    eligibility = {} if excluded is None else {"replay_eligibility": {
        "policy": "exclude_empty_board_pass_pass", "reason": "two_passes_from_empty_board",
        "by_source": excluded,
        **{f"excluded_{key}": sum(s[key] for s in excluded.values()) for key in ("games", "positions")},
    }}
    dataset_sha = sha256_fingerprint(spec if excluded is None else
                                     [spec, {"exclude_empty_board_pass_pass": True}])
    if historical_dedup is not None:
        selection = {"exclude_duplicate_historical_trajectories": True,
                     "selection": HISTORICAL_DEDUP_POLICY, "max_observation_rows": HISTORICAL_DEDUP_MAX_ROWS}
        dataset_sha = sha256_fingerprint([dataset_sha, selection])
        eligibility["historical_trajectory_eligibility"] = {
            **selection, "reason": "duplicate_sparse_observation_trajectory",
            "by_source": historical_dedup,
            **{f"excluded_{key}": sum(s[key] for s in historical_dedup.values())
               for key in ("games", "positions")},
        }
    if budget_filter is not None:
        selection = {"required_new_simulations": budget_filter}
        dataset_sha = sha256_fingerprint([dataset_sha, selection])
        eligibility["position_eligibility"] = {**selection, "eligible_positions": sum(
            item["positions"] for item in totals.values())}
    partition = {"dataset_fingerprint": dataset_sha, "split": split, "membership": groups}
    summary = {"dataset_fingerprint": dataset_sha, "split_fingerprint": sha256_fingerprint(partition),
               "split_counts": totals, "by_source": counts, **eligibility,
               **{key: sum(c[key] for c in totals.values()) for key in ("games", "positions")}}
    if root:
        immutable_json(root / "dataset.json", {**summary, "sources": plan["sources"]})
        immutable_json(root / "split.json", {**partition, "split_fingerprint": summary["split_fingerprint"]})
    return panels, summary
