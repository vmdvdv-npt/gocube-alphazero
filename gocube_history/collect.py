"""Read-only ingestion of Torus9 generation and Arena metadata."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from collections import defaultdict
from pathlib import Path

from gocube_golden.artifact_graph import CheckpointNode, CheckpointRef
from gocube_golden.artifact_resolver import checkpoint_node_path
from gocube_golden.run_storage import RUNS_ROOT, ALLOWED_LINEAGE_STATES, evaluations_root, lineage_dir

from .catalog import checkpoint_key, fact, first, get, number, object_file, sha, simulations
from .evaluations import arena_directory, embedded_arenas, merge_arena

MODEL = re.compile(r"M(\d+)(?:[-_].*)?", re.I)
WEIGHTS = {".pt", ".pth", ".pkl"}


def mapping(value):
    return value if isinstance(value, dict) else {}


def relative_roots(runs: Path):
    for state in sorted(ALLOWED_LINEAGE_STATES):
        yield runs / lineage_dir("torus9", "unused", state=state).relative_to(RUNS_ROOT).parent
    yield runs / "torus9/experiments"
    yield runs / "torus9/diagnostics"
    yield from sorted(runs.glob("torus9-*-active"))
    yield from sorted(runs.glob("torus9-*-archive"))


def exposed(path: Path) -> str:
    # Omit host-specific prefixes, apart from the execution revision that scopes a report.
    if "runs" in path.parts:
        i = len(path.parts) - 1 - path.parts[::-1].index("runs")
        prefix = f"execution/{path.parts[i - 1]}/" if re.fullmatch(r"[0-9a-f]{40}", path.parts[i - 1]) else ""
        return prefix + "/".join(path.parts[i:])
    if "docs" in path.parts:
        return "/".join(path.parts[path.parts.index("docs"):])
    return path.name


def local_json(root: Path, path, expected=None) -> dict:
    """Verify small referenced JSON objects without opening weights or replay rows."""
    if not path:
        return {}
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root.resolve()) or candidate.suffix != ".json":
        return {}
    if expected and candidate.is_file():
        actual = "sha256:" + hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Metadata SHA mismatch: {exposed(candidate)}")
    return object_file(candidate)


def reference(raw: dict | None, lineage: str | None = None) -> dict | None:
    if not isinstance(raw, dict):
        return None
    path = first(raw.get("path"), raw.get("checkpoint"), raw.get("metadata_path"))
    model = first(raw.get("checkpoint_id"), raw.get("label"), raw.get("checkpoint_label"), raw.get("checkpoint"))
    owner = first(raw.get("lineage_id"), raw.get("parent_lineage"), raw.get("run_id"))
    if isinstance(path, str) and Path(path).parent.name == "checkpoints":
        owner = owner or (Path(path).parent.parent.name if Path(path).is_absolute() else None)
        model = model or Path(path).stem
    if not isinstance(model, str):
        return None
    model = Path(model).name.removesuffix(".metadata.json").removesuffix(".pt")
    if re.fullmatch(r"[Mm]0*\d+", model):
        model = f"M{int(model[1:])}"
    return {"lineage": owner or lineage, "id": model, "sha256": sha(first(raw.get("sha256"), raw.get("artifact_sha256")))}


def ledger_rows(path: Path, shards: list[dict]) -> list[tuple[dict, str]]:
    rows = []
    for shard in shards:
        if shard.get("path"):
            telemetry = path / "replay" / Path(shard["path"]).with_suffix(".telemetry.json").name
            rows.append((object_file(telemetry), exposed(telemetry)))
    return rows


def add_sum(metrics: dict, rows: list, name: str, keys: tuple) -> None:
    if not rows:
        return
    values = [first(*(row.get(key) for key in keys)) for row, _ in rows]
    if all(number(value) for value in values):
        metrics[name] = fact(sum(values), [source for _, source in rows])


def generation_metrics(summary: dict, summary_source: str, selfplay: dict, config_source: str,
                       rows: list, kind: str, fallback: list, shards: list) -> tuple[dict, dict]:
    sp = mapping(summary.get("orchestrator_selfplay"))
    training = mapping(summary.get("training"))
    pcr = dict(mapping(first(summary.get("pcr"), selfplay.get("pcr"))))
    for mode in ("cheap", "full"):
        budget = first(summary.get(f"pcr_{mode}_simulations"), pcr.get(f"{mode}_simulations"))
        moves = summary.get(f"pcr_{mode}_positions")
        if moves is None and rows and all(number(row.get(f"pcr_{mode}_positions")) for row, _ in rows):
            moves = sum(row[f"pcr_{mode}_positions"] for row, _ in rows)
        if budget is not None:
            pcr[f"{mode}_simulations"] = budget
        if moves is not None:
            pcr[f"{mode}_moves"] = moves
    if summary.get("search_mode") == "pcr" and not pcr:
        pcr = {"mode": "pcr"}
    spent = {}
    for name, keys in {
        "games": ("games_completed",), "moves": ("total_moves",),
        "inference_requests": ("inference_requests", "inference_rows"),
        "selfplay_seconds": ("wall_time_sec",), "simulations": ("simulations_executed", "total_mcts_simulations", "total_simulations"),
    }.items():
        add_sum(spent, rows, name, keys)
    moves = first(summary.get("total_moves"), sp.get("moves"), spent.get("moves", {}).get("value"),
                  summary.get("raw_positions") if summary.get("search_mode") in ("pcr", "fixed") else None)
    # Positions from ordinary production self-play have one record per played move.
    sources = {
        "games": first(summary.get("games"), sp.get("games")),
        "moves": moves,
        "inference_requests": first(sp.get("inference_requests"), get(summary, "inference", "total_inference_rows")),
        "selfplay_seconds": first(summary.get("self_play_wall_time_sec"), sp.get("selfplay_time_sec")),
        "updates": first(summary.get("updates"), training.get("optimizer_steps"), training.get("updates")),
        "samples": first(summary.get("processed_samples"), training.get("samples_consumed")),
        "training_seconds": first(summary.get("training_wall_time_sec"), get(training, "phase_timing", "train_wall_time_sec")),
        "reanalysis_simulations": first(summary.get("reanalysis_simulations"), get(summary, "reanalysis", "simulations_executed")),
    }
    for metric, count in sources.items():
        quality = "estimated" if metric == "selfplay_seconds" and "mtime" in summary.get("wall_time_source", "") else "exact"
        if metric not in spent and number(count):
            spent[metric] = fact(count, summary_source, quality)
    if "games" not in spent and shards and all(number(s.get("games")) for s in shards):
        spent["games"] = fact(sum(s["games"] for s in shards), fallback[0])
    if "simulations" not in spent:
        estimate = simulations({**sp, **summary}, pcr, selfplay.get("mcts_simulations"), moves,
                               [summary_source, *(config_source if isinstance(config_source, list) else [config_source]),
                                *(spent.get("moves", {}).get("source", []) if rows and isinstance(
                                    spent.get("moves", {}).get("source"), list) else [])])
        if estimate:
            spent["simulations"] = estimate
    if "updates" not in spent and number(fallback[1]):
        spent["updates"] = fact(fallback[1], fallback[0])
    if "samples" not in spent and "updates" in spent and number(fallback[2]):
        spent["samples"] = fact(spent["updates"]["value"] * fallback[2], fallback[0], "estimated", "updates × resolved batch size")
    if kind in ("initialization", "conversion", "offline") or (kind == "adaptation" and not shards):
        for metric in ("games", "moves", "simulations", "inference_requests", "selfplay_seconds"):
            spent[metric] = fact(0, fallback[0], basis="no new self-play")
    if kind in ("initialization", "conversion"):
        for metric in ("updates", "samples", "training_seconds", "reanalysis_simulations"):
            spent[metric] = fact(0, fallback[0], basis="checkpoint initialization or conversion")
    return spent, pcr


def completion_paths(root: Path, n: int | None):
    if n is None:
        return ()
    return tuple(root / f"iter-{token}-summary.json" for token in dict.fromkeys((f"{n:02}", str(n), f"{n:04}")))


def infer_commit(root, n, meta, manifest, provenance):
    result = root / "runtime/results" / f"train-one-{n:04}.json" if n is not None else None
    for data, source, keys in (
        (object_file(result) if result else {}, result, ("execution_code_commit",)),
        (provenance, None, ("execution_code_commit", "git_commit")),
        (meta, None, ("git_commit", "converter_git_commit")),
        (manifest if not manifest.get("code_revision_history") else {}, root / "manifest.json",
         ("execution_code_commit", "git_commit")),
    ):
        value = first(*(data.get(key) for key in keys))
        if value:
            return value, exposed(source) if source else None
    return None, None


@lru_cache(maxsize=200)
def historical_profile(repo, commit, locator):
    if not (re.fullmatch(r"[0-9a-f]{40}", commit or "") and locator
            and Path(locator).parts[:1] == ("configs",) and ".." not in Path(locator).parts):
        return {}
    result = subprocess.run(["git", "show", f"{commit}:{locator}"], cwd=repo, capture_output=True, check=False)
    return mapping(json.loads(result.stdout)) if result.returncode == 0 else {}


def collect_checkpoints(root: Path, manifest: dict, repo: Path) -> dict:
    lineage = first(manifest.get("lineage_id"), manifest.get("run_id"), root.name)
    hashes = manifest.get("checkpoint_hashes") or {}
    locators = {path: sha(value) for path, value in hashes.items()
                if Path(path).suffix in WEIGHTS and sha(value)}
    claimed = {Path(path).stem: (path, value) for path, value in locators.items()
               if Path(path).parent in (Path("checkpoints"), Path("."))}
    for path in sorted((root / "metadata/checkpoints").glob("*.json")):
        checkpoint = object_file(path).get("checkpoint") or {}
        loc, ident = checkpoint.get("path"), checkpoint.get("sha256")
        if loc in locators and ident == locators[loc] and ident not in {v[1] for v in claimed.values()}:
            claimed[path.stem] = (loc, ident)
    # Older manifests sometimes register only the run. Their sidecars can establish identity.
    if not hashes:
        for path in sorted((root / "checkpoints").glob("*.metadata.json")):
            ident = sha(object_file(path).get("artifact_sha256"))
            if ident:
                model = path.name.removesuffix(".metadata.json")
                claimed[model] = (f"checkpoints/{model}.pt", ident)
    settings_path = next((root / name for name in ("resolved-config.json", "run-spec.json", "config.json")
                          if (root / name).is_file()), root / "manifest.json")
    settings = object_file(settings_path)
    records = {}
    for model, (loc, ident) in sorted(claimed.items()):
        match = MODEL.fullmatch(model)
        n = int(match[1]) if match else None
        ref = {"lineage": lineage, "id": model, "sha256": ident}
        sidecar = root / loc
        meta_path = sidecar.with_suffix(".metadata.json")
        meta = object_file(meta_path)
        node = None
        if "/" in loc:
            node_path = checkpoint_node_path(root, CheckpointRef("torus9", lineage, model, n or 0, loc, ident))
            raw_node = object_file(node_path)
            if raw_node:
                node = CheckpointNode.from_dict(raw_node)
                if (node.checkpoint.lineage_id, node.checkpoint.checkpoint_id, node.checkpoint.sha256) != (lineage, model, ident):
                    raise ValueError(f"Manifest identity disagrees with {exposed(node_path)}")
        commits = manifest.get("generation_commits") or {}
        snapshot = loc.startswith("snapshots/")
        committed = commits.get(str(n), {})
        if commits and not snapshot and re.fullmatch(r"M\d+", model) and not committed:
            continue
        marker = local_json(root, committed.get("path"), committed.get("sha256"))
        if committed and (not marker or (not snapshot and marker.get("checkpoint_sha256") != ident)):
            continue
        if not snapshot and marker.get("checkpoint_metadata_sha256"):
            meta = local_json(root, meta_path.relative_to(root), marker["checkpoint_metadata_sha256"])
        summary_path = next((path for path in completion_paths(root, n) if path.is_file()), root / "manifest.json")
        summary = (local_json(root, summary_path.relative_to(root), marker.get("summary_sha256"))
                   if summary_path.name != "manifest.json" else {})
        if summary.get("status") not in (None, "COMPLETED"):
            continue
        node_source = exposed(node_path) if node else exposed(meta_path if meta else root / "manifest.json")
        config = local_json(root, node.effective_config.artifact.path, node.effective_config.artifact.sha256) if node else {}
        config_source = exposed(root / node.effective_config.artifact.path) if config else exposed(settings_path)
        provenance = local_json(root, node.provenance.path, node.provenance.sha256) if node else {}
        profile_locator = settings.get("profile_path")
        revision = first(meta.get("git_commit"), manifest.get("git_commit"))
        profile = historical_profile(repo, revision, profile_locator) if not config else {}
        data = config or profile or settings
        selfplay = mapping(data.get("self_play"))
        training = mapping(data.get("training"))
        if not config:
            tunables = mapping(manifest.get("operator_tunables"))
            driver = get(settings, "generation", "driver_config") or {}
            science = mapping(meta.get("scientific_contract"))
            selfplay = {**selfplay, **{k: v for k, v in {
                "mcts_simulations": tunables.get("self_play_mcts_simulations"),
                "games_per_iteration": driver.get("games"),
            }.items() if v is not None}}
            training = {**training, **{k: v for k, v in {
                "learning_rate": first(science.get("learning_rate"), tunables.get("learning_rate")),
                "batch_size": science.get("batch_size"),
                "optimizer_steps_per_iteration": first(science.get("optimizer_steps"), driver.get("optimizer_steps_per_iteration")),
            }.items() if v is not None}}
            config_source = [exposed(settings_path), exposed(root / "manifest.json")]
            if profile:
                config_source.append(f"git:{revision}:{profile_locator}")
            if science:
                config_source.append(exposed(meta_path))
        if settings.get("selfplay_simulations") and not selfplay.get("mcts_simulations"):
            selfplay = {**selfplay, "mcts_simulations": settings["selfplay_simulations"]}
        replay = mapping(data.get("replay"))
        if not config:
            replay = {**replay, **{key: value for key, value in {
                "generations": first(meta.get("replay_generations"), meta.get("rolling_generations"), settings.get("replay_generations")),
                "cap": meta.get("maximum_replay_positions"),
                "policy": meta.get("replay_policy"),
            }.items() if value is not None and not isinstance(value, dict)}}
        inherited = reference(get(config, "extensions", "adaptation_parent"), lineage)
        source = reference({"checkpoint_id": meta.get("source_checkpoint"), "lineage_id": meta.get("source_lineage"),
                            "sha256": meta.get("source_checkpoint_sha256")}, lineage)
        raw_parent = node.parent.to_dict() if node and node.parent else first(
            meta.get("parent_checkpoint"), meta.get("parent_checkpoint_identity"), meta.get("input_checkpoint"))
        parent = first(reference(raw_parent, lineage), inherited, source)
        declared_parent = reference(manifest.get("parent_checkpoint"), lineage)
        if not parent and declared_parent and declared_parent["lineage"] != lineage:
            parent = declared_parent
        # The legacy M0 run published an ordered sequence plus optimizer continuity evidence.
        before = get(summary, "training", "adam_step_before")
        previous = f"M{n - 1}" if n else None
        if not parent and not node and previous in claimed and before is not None:
            prev_meta = object_file((root / claimed[previous][0]).with_suffix(".metadata.json"))
            if before == prev_meta.get("adam_step"):
                parent = {"lineage": lineage, "id": previous, "sha256": claimed[previous][1]}
                node_source = exposed(summary_path)
        adaptation = meta.get("adaptation_update")
        genesis = bool(get(manifest, "m0", "fresh_initialization") and n == 0) or bool(node and node.genesis and not parent)
        kind = ("adaptation" if adaptation is not None else "offline" if summary.get("offline_replay")
                else "conversion" if source and not summary else "initialization" if genesis else "training")
        ledger_path = root / node.fresh_replay.path if node and node.fresh_replay else root / "missing.json"
        ledger = (local_json(root, node.fresh_replay.path, node.fresh_replay.sha256)
                  if node and node.fresh_replay else {})
        shards = first(ledger.get("fresh_shards"), ledger.get("shards"), [])
        imports = [*ledger.get("training_replay_ids", []), *meta.get("replay_ids", [])]
        for bucket in get(config, "extensions", "initial_replay_buckets") or []:
            imports.extend(s.get("sha") for s in bucket.get("shards", []))
        local_shards = []
        for shard in shards:
            relative = Path(shard.get("path", ""))
            if kind == "offline" or (relative.is_absolute() and relative.parent.parent.name != lineage):
                imports.append(shard.get("sha"))
            else:
                local_shards.append(shard)
        batch = first(summary.get("batch_size"), get(summary, "training", "batch_size"),
                      meta.get("batch_size"), training.get("batch_size"), settings.get("batch_size"))
        completed_updates = (adaptation - int(parent["id"].split("-")[-1])
                             if adaptation and parent and parent["id"].startswith("update-") else 0 if adaptation == 0 else None)
        rows = ledger_rows(root, local_shards)
        spend, pcr = generation_metrics(summary, exposed(summary_path), selfplay, config_source, rows,
                                        kind, (exposed(ledger_path) if ledger else node_source, completed_updates, batch),
                                        local_shards)
        if adaptation == 0:
            for metric in ("updates", "samples", "training_seconds"):
                spend[metric] = fact(0, node_source, basis="adaptation bootstrap")
        if snapshot:
            kind = "training_snapshot"
            evidence_path = sidecar.parent / "evidence.json"
            evidence = object_file(evidence_path)
            updates = evidence.get("update")
            batches = [entry.get("batch_size") for entry in evidence.get("metrics", [])]
            for metric in ("updates", "samples", "training_seconds"):
                spend.pop(metric, None)
            if number(updates) and updates == len(batches):
                spend["updates"] = fact(updates, exposed(evidence_path))
                if all(number(size) for size in batches):
                    spend["samples"] = fact(sum(batches), exposed(evidence_path))
        # An absent adaptation ledger cannot establish a zero.
        if kind == "adaptation" and not ledger:
            for metric in ("games", "moves", "simulations", "inference_requests", "selfplay_seconds"):
                spend.pop(metric, None)
        architecture = mapping(meta.get("architecture_config") or get(settings, "network"))
        lr = first(summary.get("learning_rate"), meta.get("learning_rate"), training.get("learning_rate"))
        groups = meta.get("optimizer_parameter_groups") or []
        if lr is None and len(groups) == 1 and isinstance(groups, list):
            lr = get(groups[0], "lr")
        adaptation_lrs = None
        if adaptation:
            update_path = root / "training" / f"update-{adaptation:04}.json"
            group_stats = object_file(update_path).get("groups") or {}
            adaptation_lrs = sorted({value["lr"] for value in group_stats.values() if number(value.get("lr"))})
            if adaptation_lrs:
                lr = max(adaptation_lrs)
        rules_id = first(meta.get("rules_profile_id"), get(data, "rules", "profile_id"))
        komi = first(meta.get("komi"), selfplay.get("komi"), get(data, "rules", "komi"))
        if komi == 7.5:
            komi = None
        commit, commit_source = infer_commit(root, n, meta, manifest, provenance)
        heartbeat = root / "runtime/heartbeats" / f"generation-{n:04}.json" if n is not None else None
        finish = first(summary.get("completed_at"), provenance.get("completed_at"), marker.get("completed_at"))
        finish_source = exposed(summary_path) if finish else None
        if not snapshot and not finish and heartbeat and heartbeat.is_file():
            beat = object_file(heartbeat)
            if str(beat.get("phase", "")).lower() in {"completed", "complete", "committed"}:
                finish = beat.get("updated_at")
                if not finish and number(beat.get("progress_at")):
                    finish = datetime.fromtimestamp(beat["progress_at"], timezone.utc).isoformat()
                if finish:
                    finish_source = exposed(heartbeat)
        dated = summary_path if summary else meta_path if adaptation is not None else None
        if not finish and not snapshot and dated and dated.is_file():
            finish = datetime.fromtimestamp(dated.stat().st_mtime, timezone.utc).isoformat()
            finish_source = exposed(dated) + " (file modification time)"
        if not finish and genesis:
            finish = manifest.get("created_at")
            if finish:
                finish_source = exposed(root / "manifest.json")
        config_row = {
            "lr": lr, "batch": batch, "configured_updates": training.get("optimizer_steps_per_iteration"),
            "configured_games": selfplay.get("games_per_iteration"), "mcts": selfplay.get("mcts_simulations"),
            "pcr": pcr or None, "replay": {k: v for k, v in replay.items() if k in
                {"cap", "generations", "sampling", "policy", "window", "schema"}} or None,
            "architecture": first(meta.get("architecture_id"), get(data, "compatibility", "architecture_id")),
            "input_channels": first(architecture.get("input_channels"), get(data, "compatibility", "input_channels")),
            "blocks": architecture.get("blocks"), "hidden": architecture.get("hidden"),
            "komi": komi, "rules": rules_id, "rules_sha256": first(meta.get("rules_fingerprint"), get(data,"rules","fingerprint")),
            "driver": first(get(config, "extensions", "training_driver"), meta.get("ordinary_schema")),
            "lr_policy": training.get("lr_policy"), "group_lrs": adaptation_lrs or None,
            "search_mode": first(summary.get("search_mode"), selfplay.get("search_mode")),
            "tree_reuse": selfplay.get("tree_reuse"),
        }
        fresh_identity = first(spend.get("games", {}).get("value"), 0)
        fresh = sorted({s["sha"] for s in local_shards if sha(s.get("sha"))})
        fallback_sha = first(get(summary, "orchestrator_selfplay", "selfplay_artifact_sha256"),
                             node.fresh_replay.sha256 if node and node.fresh_replay and not ledger else None)
        if not fresh and fallback_sha and (fresh_identity > 0 or kind == "training"):
            fresh = [fallback_sha]
        records[checkpoint_key(ref)] = {
            "checkpoint": ref, "generation": n, "adaptation_update": adaptation, "kind": kind,
            "parent": parent, "ancestry_root": genesis and not parent, "completed_at": finish,
            "execution_commit": commit, "config": {k: v for k, v in config_row.items() if v is not None},
            "fresh": fresh, "replay_inputs": sorted({sha(s) for s in imports if sha(s)}), "metrics": spend,
            "sources": {k: v for k, v in {
                "identity": exposed(root / "manifest.json") if loc in locators else exposed(meta_path),
                "parent": node_source if parent else None,
                "config": config_source, "group_lrs": exposed(update_path) if adaptation_lrs else None, "sidecar": exposed(meta_path) if meta else None,
                "commit": commit_source or (exposed(meta_path) if meta.get("git_commit") else None),
                "completion": finish_source,
            }.items() if v},
        }
    split_snapshot_work(records)
    return records


def split_snapshot_work(records: dict) -> None:
    """Turn a committed prefix and full generation into disjoint optimizer work."""
    snapshots = {row["generation"]: row for row in records.values() if row["kind"] == "training_snapshot"}
    for row in records.values():
        snapshot = snapshots.get(row["generation"])
        if not snapshot or row["kind"] != "training" or row["fresh"] != snapshot["fresh"]:
            continue
        if row["parent"] != snapshot["parent"]:
            continue
        full = row["metrics"]
        prefix = snapshot["metrics"]
        if "updates" not in prefix or prefix["updates"]["value"] >= full.get("updates", {}).get("value", 0):
            continue
        row["budget_parent"] = snapshot["checkpoint"]
        row["sources"]["budget_parent"] = prefix["updates"]["source"]
        if "training_seconds" in full and "training_seconds" not in prefix:
            row["project_metrics"] = {"training_seconds": full["training_seconds"]}
        for metric in ("updates", "samples", "training_seconds"):
            if metric in full and metric in prefix:
                full[metric] = fact(full[metric]["value"] - prefix[metric]["value"],
                                    [full[metric]["source"], prefix[metric]["source"]])
            else:
                full.pop(metric, None)


def merge_checkpoint(prior: dict, row: dict) -> dict:
    merged = {**prior, **{k: v for k, v in row.items() if v not in (None, {}, []) or k not in prior}}
    merged["config"] = {**prior.get("config", {}), **row["config"]}
    merged["sources"] = {**prior.get("sources", {}), **row["sources"]}
    merged["metrics"] = {**prior.get("metrics", {})}
    for metric, value in row["metrics"].items():
        if value["quality"] == "exact" or merged["metrics"].get(metric, {}).get("quality") != "exact":
            merged["metrics"][metric] = value
    return merged


def ingest(catalog: dict, runs: Path, repo: Path, extra_evaluations: list[Path]) -> list[str]:
    warnings = []
    arenas = []
    previous_sources = set()
    for namespace in relative_roots(runs):
        for root in sorted(namespace.glob("*")):
            if not root.is_dir() or root.resolve() in previous_sources:
                continue
            previous_sources.add(root.resolve())
            try:
                manifest = object_file(root / "manifest.json")
                if not manifest or manifest.get("topology") not in (None, "torus9"):
                    continue
                collected = collect_checkpoints(root, manifest, repo)
            except (ValueError, OSError) as exc:
                warnings.append(f"{exposed(root)}: {exc}")
                continue
            for key, row in collected.items():
                catalog["checkpoints"][key] = merge_checkpoint(catalog["checkpoints"].get(key, {}), row)
            owner = first(manifest.get("lineage_id"), manifest.get("run_id"), root.name)
            arenas.extend((p.parent, owner) for name in ("arena", "reports", "ablation", "bringup")
                          for p in (root / name).rglob("summary.json"))
            arenas.extend((p.parent, owner) for p in (root / "arena").rglob("result.json"))
            arenas.extend(embedded_arenas(root / "runtime/state.json"))
    canonical = runs / evaluations_root("torus9").relative_to(RUNS_ROOT)
    for namespace in [canonical, *extra_evaluations, repo / "docs/arena-legion-sweep-20260916",
                      repo / "docs/experiments/legacy-bundles"]:
        arenas.extend((p.parent, None) for filename in ("summary.json", "result.json") for p in namespace.rglob(filename))
    for state in sorted((runs / "torus9/orchestration/workflows").glob("*/state.json")):
        arenas.extend(embedded_arenas(state))
    index = defaultdict(list)
    for row in catalog["checkpoints"].values():
        ref = row["checkpoint"]
        index[(ref["lineage"], ref["id"])].append(ref)
        index[ref["sha256"]].append(ref)
    seen = set()
    for evidence, owner in arenas:
        try:
            if isinstance(evidence, Path):
                path = evidence.resolve()
                if path in seen:
                    continue
                seen.add(path)
                row = arena_directory(path, owner, index)
            else:
                row = arena_directory(None, owner, index, evidence)
            if row:
                merge_arena(catalog["arenas"], row)
        except (OSError, ValueError) as exc:
            warnings.append(str(exc))
    return warnings
