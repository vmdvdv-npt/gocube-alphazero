"""Reopen an interrupted ordinary generation after repairing its Git runtime."""
from __future__ import annotations

from pathlib import Path

from ..process_supervision import process_group_exists, read_active_child, read_json
from .immutable_runtime import ImmutableRuntimeManager, execution_commit_from_lineage
from .pause import PausePaths
from .workflow import WorkflowRunner, _now


def recover_generation_runtime(*, spec, runs_root, repo_root, commit):
    """The caller owns the registration lock. The original pin stays in force."""
    from .execution_permit import require_job_entry
    require_job_entry()
    if (len(spec.steps) != 1 or spec.steps[0].action != "continuous_training"
            or spec.steps[0].config["lineage_id"] != spec.workflow_id):
        raise ValueError("runtime recovery requires a single ordinary training step")
    base = Path(runs_root) / spec.topology
    workflow = WorkflowRunner(spec, root=base / "orchestration" / "workflows" / spec.workflow_id)
    paths = PausePaths(base / "active" / spec.workflow_id)
    if not workflow.state_path.is_file() or not workflow.lock_path.is_file():
        raise ValueError("runtime recovery requires an existing workflow")

    with workflow._exclusive_lock(controller=False):
        state = workflow._load_or_create()
        record = state["steps"][spec.steps[0].step_id]
        lineage = read_json(paths.state)
        manifest = read_json(paths.lineage / "manifest.json")
        if (manifest["lineage_id"] != spec.workflow_id or manifest["topology"] != spec.topology
                or manifest["status"] != "ACTIVE" or execution_commit_from_lineage(paths.lineage) != commit
                or lineage["state"] != "RUNNING" or lineage["active_phase"] != "generation"
                or paths.request.exists() or (paths.lineage / "control" / "soft-stop.json").exists()):
            raise ValueError("runtime recovery requires an interrupted active generation on the registered pin")

        child = read_active_child(paths.state.parent / "active-child.json")
        if child is not None:
            execution = f"{spec.workflow_id}:generation:{lineage['active_generation']}"
            group = child["process_group"]
            if child["execution_id"] != execution or type(group) is not int or group <= 1:
                raise ValueError("recorded generation child does not match this workflow")
            if process_group_exists(group):
                raise ValueError("runtime recovery requires the recorded process group to have exited")
        if (paths.state.parent / "supervisor-stop.json").exists():
            raise ValueError("runtime recovery cannot reopen a durable supervisor stop")

        error = record.get("error", {})
        if state["state"] == record["status"] == "FAILED":
            message = error.get("message", "")
            if (error.get("type") != "RuntimeIntegrityError"
                    or f"cannot create immutable runtime worktree for {commit}:" not in message
                    or "is a missing but already registered worktree" not in message):
                raise ValueError("runtime recovery does not match the recorded workflow failure")
        elif state["state"] != "RUNNING" or record["status"] not in {"RUNNING", "PENDING"}:
            raise ValueError("runtime recovery requires an interrupted workflow")

        runtime = ImmutableRuntimeManager(repo_root).ensure(commit)
        # Older pinned controllers materialize a second runtime relative to
        # their own checkout. Repair it before reopening the workflow.
        ImmutableRuntimeManager(runtime.path).ensure(commit)
        if state["state"] == "FAILED":
            state["events"].append({
                "at": _now(), "step_id": spec.steps[0].step_id, "status": "RUNTIME_RECOVERED",
                "execution_code_commit": commit, "generation": lineage["active_generation"], "error": error,
            })
            state["state"] = "RUNNING"
            state.pop("failure", None)
            record.pop("error", None)
            record["status"] = "PENDING"
            workflow._persist(state, strict=True)
        return runtime
