"""Advance the execution pin of a legacy job at a committed generation boundary."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

from ..artifact_graph import validate_generation_commit
from ..process_supervision import atomic_write_json, atomic_write_text
from ..provenance import canonical_json, capture_code_identity, sha256_fingerprint
from .contracts import CheckpointRef, EffectiveConfig
from .pause import PausePaths, sync_directory
from .torus9_production import _advance_lineage_code_pin, _durable_execution_commit
from .workflow import WorkflowRunner, WorkflowSpec, _now


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_completed_rollover(plan: Path) -> None:
    try:
        journal = _read(plan / "execution-rollover.json")
    except FileNotFoundError:
        return
    if journal["state"] != "COMPLETED":
        raise ValueError("execution rollover is pending; repeat the same rollover before launching")
    if _read(plan / "execution-commit.json")["commit"] != journal["to_commit"]:
        raise ValueError("execution pin differs from the completed rollover")


def _verify_checkpoint(root, ref, config):
    import torch
    from ..torus9_five_channel_training import OrdinaryTrainer, SCHEMA

    node = validate_generation_commit(root=root, lineage_id=root.name, generation=ref.generation)
    if node.checkpoint != ref:
        raise ValueError("soft-stopped checkpoint differs from the committed checkpoint")
    path = root / ref.path
    payload = torch.load(path, map_location="cpu", weights_only=True)
    replay = root / "replay" / f"rolling-after-{ref.generation:02d}.jsonl"
    if (payload["metadata"]["ordinary_schema"] != SCHEMA
            or payload["metadata"]["parent_checkpoint"] != node.parent.to_dict()
            or payload["metadata"]["config_hash"] != config.fingerprint
            or payload["replay_buckets"] != [json.loads(row) for row in replay.read_text().splitlines()]):
        raise ValueError("committed checkpoint does not contain the expected config and rolling replay")
    del payload
    learner = OrdinaryTrainer(path, learning_rate=config.training["learning_rate"],
                              seed=config.execution["training_master_seed"],
                              gradient_clip=config.training["gradient_clip"],
                              batch_size=config.training["batch_size"], device="cpu")
    return learner.update


def rollover_legacy_job(validated, *, runs_root, repo_root, from_commit, check_only):
    from .execution_permit import require_job_entry
    require_job_entry()
    job = validated["parameters"]
    spec = WorkflowSpec.from_dict(validated["resolved"]["workflow"])
    if (len(spec.steps) != 1 or spec.steps[0].action != "continuous_training"
            or spec.steps[0].config["lineage_id"] != spec.workflow_id):
        raise ValueError("rollover requires a registered single-step ordinary training job")
    step = spec.steps[0]
    base = Path(runs_root).resolve() / spec.topology
    lineage = base / "active" / spec.workflow_id
    plan = base / "orchestration" / "jobs" / spec.workflow_id
    workflow = WorkflowRunner(spec, root=base / "orchestration" / "workflows" / spec.workflow_id)
    code = capture_code_identity(repo_root)
    target = code.git_commit_sha
    if target == from_commit or not code.working_tree_clean:
        raise ValueError("rollover requires a different committed revision in a clean worktree")

    with (plan / ".registration.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (_read(plan / "parameters.json") != job
                or _read(plan / "resolved.json") != validated["resolved"]):
            raise ValueError("rollover requires the original parameters and identical resolved plan")
        if not workflow.lock_path.is_file() or not workflow.state_path.is_file():
            raise ValueError("rollover requires a durably stopped workflow")
        with workflow._exclusive_lock(controller=False):
            return _rollover_locked(workflow, step, lineage, plan, code, from_commit, check_only)


def _rollover_locked(workflow, step, lineage, plan, code, from_commit, check_only):
    target = code.git_commit_sha
    state = workflow._load_or_create()
    record = state["steps"][step.step_id]
    paths = PausePaths(lineage)
    saved = _read(paths.state)
    manifest_path = lineage / "manifest.json"
    manifest = _read(manifest_path)
    pin_path = plan / "execution-commit.json"
    pin = _read(pin_path)
    job_pin = pin["commit"]
    lineage_pin = _durable_execution_commit(manifest)
    journal_path = plan / "execution-rollover.json"
    try:
        journal = _read(journal_path)
    except FileNotFoundError:
        journal = None

    config = EffectiveConfig.from_dict(step.config["effective_config"])
    ref = CheckpointRef.from_dict(saved["current_checkpoint"])
    identity = {"schema": "gocube-legacy-rollover-v1", "run_id": lineage.name,
                "from_commit": from_commit, "to_commit": target, "checkpoint": ref.to_dict()}
    if journal is not None:
        if any(journal[key] != value for key, value in identity.items()):
            raise ValueError("rollover differs from the recorded boundary")
        if journal["state"] == "COMPLETED" and job_pin == lineage_pin == target:
            return journal
        if (journal["state"] != "PREPARED" or job_pin not in {from_commit, target}
                or lineage_pin not in {from_commit, target}):
            raise ValueError("rollover journal and execution pins disagree")
    elif job_pin != from_commit or lineage_pin != from_commit:
        raise ValueError("both execution pins must match --from-commit")
    if (manifest["status"] != "ACTIVE" or manifest["lineage_id"] != lineage.name
            or manifest["topology"] != ref.topology or ref.lineage_id != lineage.name
            or saved["state"] != "SOFT_STOPPED" or saved["last_committed_generation"] != ref.generation
            or saved.get("active_phase") is not None or saved.get("active_generation") is not None
            or not saved["soft_stop_requested"] or not (lineage / "control" / "soft-stop.json").is_file()
            or paths.request.exists() or (paths.state.parent / "active-child.json").exists()
            or (paths.state.parent / "execution-intent.json").exists()
            or manifest["config_fingerprint"] != config.fingerprint
            or saved["effective_config_fingerprint"] != config.fingerprint
            or saved["parent_checkpoint"] != step.config["parent_checkpoint"]):
        raise ValueError("lineage is not at a matching, committed legacy soft-stop boundary")
    outputs = record["outputs"]
    reopened = (state["state"] == "RUNNING" and record["status"] == "PENDING"
                and journal is not None and state["events"][-1].get("to_commit") == target)
    legacy_stop = (state["state"] == record["status"] == "COMPLETED"
                   and outputs.get("state") == "SOFT_STOPPED"
                   and outputs.get("lineage_root") == str(lineage)
                   and outputs.get("checkpoint") == ref.to_dict())
    if not (legacy_stop or reopened):
        raise ValueError("workflow did not record the same legacy soft stop")
    update = _verify_checkpoint(lineage, ref, config)
    if journal is not None and journal["optimizer_update"] != update:
        raise ValueError("rollover optimizer clock differs from the recorded boundary")
    report = {**identity, "optimizer_update": update}
    if check_only:
        return {**report, "state": "VALIDATED"}
    if journal is None:
        atomic_write_json(journal_path, {**report, "state": "PREPARED"}, strict=True)
    # Pin the controller before touching the lineage. Until the new
    # controller can verify the journal, the old workflow remains terminal.
    pin["commit"] = target
    if "registration_sha256" in pin:
        pin["registration_sha256"] = sha256_fingerprint([
            target, pin["submission_sha256"], _read(plan / "parameters.json"), _read(plan / "resolved.json")])
    atomic_write_text(pin_path, canonical_json(pin) + "\n", strict=True)
    updated = _advance_lineage_code_pin(manifest, git_commit=target, git_tree=code.git_tree_sha,
                                       working_tree_clean=code.working_tree_clean, allow_code_rollover=True)
    updated["execution_rollover"] = "yes"
    atomic_write_text(manifest_path, canonical_json(updated) + "\n", strict=True)
    if not reopened:
        state["events"].append({"at": _now(), "step_id": step.step_id,
                                "status": "EXECUTION_ROLLOVER", "from_commit": from_commit,
                                "to_commit": target, "checkpoint": ref.to_dict()})
        state["state"] = "RUNNING"
        record["status"] = "PENDING"
        state.pop("completed_at", None)
        record.pop("completed_at", None)
        record["timestamps"].pop("completed_at", None)
        workflow._persist(state, strict=True)
    sync_directory(workflow.root)
    result = {**report, "state": "COMPLETED"}
    atomic_write_json(journal_path, result, strict=True)
    return result
