"""Publish a verified replay-only snapshot of a drained frozen collection."""
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import re

import torch

from ..artifact_catalog import ArtifactCatalog
from ..process_supervision import atomic_write_json
from ..provenance import sha256_fingerprint
from ..run_lifecycle import assert_child_exited, lineage_lock_path
from .artifact_resolver import ArtifactResolver
from .collection_queue import QueueJournal
from .contracts import CheckpointRef, EffectiveConfig
from .execution_permit import require_job_entry
from .frozen_collection import _identity, generation_mix, quota_end
from .operator_job import registration_root
from .production_lineage import ProductionLineage
from .scratch_data import immutable_json


def _read(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or unsafe collection artifact: {path.name}")
    return json.loads(path.read_text())


def export_id(source_id):
    return "stopped-replay-" + sha256_fingerprint(source_id).split(":")[1][:20]


def is_exported(runs, source_id):
    """A complete export is the durable resume fence, outside the source."""
    lineage_id = export_id(source_id)
    base = Path(runs) / "torus9"
    fence = base / "orchestration/jobs" / source_id / "stopped-replay-export.json"
    if fence.exists() or fence.is_symlink():
        record = _read(fence)
        if record.get("source_lineage") != source_id or record.get("export_lineage") != lineage_id:
            raise ValueError("Invalid stopped replay resume fence")
        return True
    for folder in ("active", "archive"):
        root = base / folder / lineage_id
        state = root / "runtime/state.json"
        if not state.exists():
            continue
        saved = _read(state)
        if (saved.get("state") == "COMPLETED" and saved.get("source_lineage") == source_id
                and saved.get("lineage_id") == lineage_id
                and _read(root / "manifest.json").get("experiment", {}).get("arm") == "stopped-replay"):
            return True
    return False


def _source(registered, source, workflow, plan):
    state, controller = _read(source / "runtime/state.json"), _read(workflow / "state.json")
    ack = controller.get("acknowledged_request") or {}
    if (state["state"] != "SOFT_STOPPED" or controller["state"] != "SOFT_STOPPED"
            or controller.get("writer_lock_protocol") != 1
            or ack.get("operation") != "stop" or not ack.get("id")):
        raise ValueError("Export requires an idle, acknowledged V2 soft stop")
    assert_child_exited(source)
    if (source / "runtime/queue/finalize.json").exists():
        raise ValueError("Collection has a pending full-quota publication; reconcile its original workflow first")
    pin = _read(registered / "execution-commit.json")["commit"]
    manifest = _read(source / "manifest.json")
    effective_path = (source / "metadata/effective-config-v2"
                      / f"{state['effective_config_fingerprint']}.json")
    config = EffectiveConfig.from_dict(_read(effective_path))
    if (source.resolve() != source or manifest["status"] != "ACTIVE"
            or state["lineage_id"] != plan["run_id"] or manifest["lineage_id"] != plan["run_id"]
            or manifest["execution_code_commit"] != pin
            or manifest["config_fingerprint"] != config.fingerprint
            or state["effective_config_fingerprint"] != config.fingerprint
            or state["parent_checkpoint"] != plan["parent"] or manifest["parent_checkpoint"] != plan["parent"]
            or config.to_dict()["self_play"] != plan["self_play"]
            or config.to_dict()["extensions"].get("workflow_id") != controller["workflow_id"]):
        raise ValueError("Stopped collection and registered plan do not match")
    effective = _identity(source, effective_path)
    del effective["size_bytes"]
    return config, state["last_committed_generation"], {"stop_request_id": ack["id"], "source_commit": pin}, {
        "parent_checkpoint": plan["parent"],
        "effective_config": {"artifact": effective, "fingerprint": config.fingerprint},
    }


def _staged(source, plan, provenance, parent_path, committed):
    queue = source / "runtime/queue"
    if queue.resolve() != queue or not queue.is_dir():
        raise ValueError("Invalid stopped collection queue")
    beginning = len(committed) + 1
    end = (quota_end(plan["self_play"], beginning, plan["iterations"])
           if plan["self_play"]["collection_queue"]["mode"] == "continuous" else beginning)
    if set(committed) != {str(g) for g in range(1, beginning)}:
        raise ValueError("Stopped collection catalog has a generation gap")
    if plan["iterations"] is not None and beginning > plan["iterations"]:
        raise ValueError("No unfinished collection quota")
    journals, rows, seen = [], [], set()
    for directory in sorted(queue.iterdir()):
        if not re.fullmatch(r"g\d{4,}", directory.name):
            continue
        g = int(directory.name[1:])
        if directory.name != f"g{g:04d}" or directory.resolve() != directory:
            raise ValueError("Unsafe staged collection generation")
        if g < beginning:
            continue  # the catalog is authoritative even if cleanup had been interrupted
        paths = tuple(directory.glob("*.pt"))
        if not paths:
            continue
        if g > end:
            raise ValueError("Staged games cross the stopped quota")
        mix = generation_mix(plan["self_play"], g)
        journal = QueueJournal(source, plan, g, mix.board("9"), provenance, parent_path,
                               read_only=True)
        if not journal.valid:
            continue
        ids = {game_id for _, game_id, _ in journal.valid.values()}
        if ids & seen or len(ids) != len(journal.valid):
            raise ValueError("Duplicate game IDs in stopped collection")
        seen.update(ids)
        journals.append((mix, journal))
        rows.extend({"generation": g, **_identity(source, path)}
                    for path in journal.paths)
    if not journals:
        raise ValueError("No valid unpublished games are staged")
    return journals, rows


def _summary(journals):
    games, positions, budgets = 0, 0, {}
    by_generation = {}
    for _, journal in journals:
        count = 0
        for path, _, _ in journal.valid.values():
            game = torch.load(path, map_location="cpu", weights_only=True)["game"]
            if game is None:
                continue
            games += 1
            count += 1
            positions += len(game["z"])
            if journal.all_positions:
                for n in game["new_simulations"].tolist():
                    budgets[str(n)] = budgets.get(str(n), 0) + 1
        by_generation[str(journal.generation)] = count
    if not games:
        raise ValueError("No learner positions are staged")
    return {"valid_games": sum(len(j.valid) for _, j in journals),
            "games": games, "positions": positions, "positions_by_new_simulations": budgets,
            "learner_games_by_generation": by_generation}


def export_stopped_replay(payload, *, runs_root, validated, check_only=False):
    require_job_entry()
    runs = Path(runs_root).resolve()
    registered = registration_root(payload, runs)
    steps = validated["resolved"]["workflow"]["steps"]
    if len(steps) != 1 or steps[0]["action"] != "frozen_collection":
        raise ValueError("A registered standalone frozen collection is required")
    plan = steps[0]["config"]
    workflow_id = validated["resolved"]["workflow"]["workflow_id"]
    if (plan["run_id"] != workflow_id or plan["lineage_topology"] != "torus9"
            or plan["self_play"].get("external_player") or not plan["self_play"].get("collection_queue")):
        raise ValueError("Only standalone homogeneous internal frozen queues can be exported")
    source_id = plan["run_id"]
    lineage_id = export_id(source_id)
    workflow = registered.parent.parent / "workflows" / workflow_id
    base = runs / "torus9"
    source, destination = (base / "active" / name for name in (source_id, lineage_id))
    if ((base / "archive" / lineage_id).exists() or destination.resolve() != destination):
        raise ValueError("Stopped replay export is archived or unsafe")

    with ExitStack() as locks:
        def acquire(path, *, mode=fcntl.LOCK_EX, create=False):
            if path.resolve() != path:
                raise ValueError("Unsafe collection lock")
            handle = locks.enter_context(path.open("a" if create else "r"))
            try:
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Collection or destination is owned by another coordinator") from exc

        # The same order as a normal registered launch: registration, workflow,
        # and lineage. Older children are also covered by assert_child_exited.
        acquire(registered / ".registration.lock")
        acquire(workflow / "workflow.lock")
        for reader in sorted({source_id, plan["parent"]["lineage_id"]}):
            acquire(lineage_lock_path(workflow.parent, reader), mode=fcntl.LOCK_SH)
        config, last_committed, stop, provenance = _source(registered, source, workflow, plan)
        parent = ArtifactResolver(runs).checkpoint(CheckpointRef.from_dict(plan["parent"]))
        catalog = ArtifactCatalog.load(source / "runtime/artifact-catalog.json", root=source)
        committed = catalog.payload["generations"]
        if catalog.payload["lineage_id"] != source_id or len(committed) != last_committed:
            raise ValueError("Collection catalog owner mismatch")
        journals, staged = _staged(source, plan, provenance, parent.path, committed)
        stats = _summary(journals)
        origin = dict(source_lineage=source_id, source_config=config.fingerprint,
                      source_catalog=catalog.fingerprint, parent_checkpoint=parent.ref.to_dict(),
                      staged_sha256=sha256_fingerprint(staged), **stop)
        summary = dict(lineage_id=lineage_id, **origin, **stats,
                       generations={str(j.generation): len(j.valid) for _, j in journals})
        if check_only:
            return {"state": "VALIDATED", **summary, "output": str(destination)}
        acquire(lineage_lock_path(workflow.parent, lineage_id), create=True)
        effective = EffectiveConfig(
            topology="torus9", compatibility=dict(config.compatibility), self_play=dict(config.self_play),
            training={"iterations": 0, "optimizer_steps_per_iteration": 0},
            replay={"policy": "frozen-stopped-export"},
            extensions={"stopped_replay_origin": origin})
        output, resolved = ProductionLineage(runs).prepare(
            topology="torus9", lineage_id=lineage_id, parent=parent, effective_config=effective,
            experiment_id=workflow_id, arm_id="stopped-replay")
        target = ArtifactCatalog.load(output / "runtime/artifact-catalog.json", root=output)
        report_path = output / "report.json"
        state_path = output / "runtime/state.json"

        def fence():
            immutable_json(registered / "stopped-replay-export.json", {
                "source_lineage": source_id, "export_lineage": lineage_id,
                "stop_request_id": stop["stop_request_id"], "catalog_fingerprint": target.fingerprint,
            })
        if state_path.exists():
            result = _read(report_path)
            if (_read(state_path) != dict(summary, state="COMPLETED")
                    or any(result.get(k) != v for k, v in summary.items())
                    or result["catalog_fingerprint"] != target.fingerprint):
                raise ValueError("Existing stopped export does not match the source snapshot")
            target.verify(tuple(target.entries))
            fence()
            return result
        shards = []
        index = 0
        for mix, journal in journals:
            count = stats["learner_games_by_generation"][str(journal.generation)]
            if not count:
                continue
            index += 1
            artifacts, positions = journal.publish(mix, output, _identity, partial=True)
            for entry in artifacts:
                if entry["path"].startswith("replay/"):
                    item = {"path": entry["path"], "sha256": entry["sha256"]}
                    shards.append(dict(item, komi=journal.board.komi, board_size=9))
            target.register_generation(index, artifacts, transaction={
                "valid_games": len(journal.valid), "games": count, "positions": positions,
                "source_generation": journal.generation, "origin": origin,
                "effective_config": resolved.ref.to_dict()})
        target.verify(tuple(target.entries))
        result = dict(summary, state="COMPLETED", output=str(output), shards=shards,
                      catalog_fingerprint=target.fingerprint)
        immutable_json(report_path, result)
        # Last durable write is the publication point for consumption and resume fencing.
        atomic_write_json(state_path, dict(summary, state="COMPLETED"), strict=True)
        fence()
        return result
