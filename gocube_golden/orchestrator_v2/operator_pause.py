"""Control registered jobs at workflow boundaries or training snapshots."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import sys
import time
import uuid

from ..process_supervision import atomic_write_json
from .immutable_runtime import execution_commit_from_lineage
from .operator_job import registered_parameters
from .pause import MAX_PAUSE_SECONDS, TARGET_PAUSE_SECONDS, PausePaths, Snapshot, sync_directory
from .workflow import WorkflowSpec, arena_boundary_lock, pending_arena_stop, pending_control


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def workflow_busy(workflow):
    # Unlike PIDs and timestamps, kernel locks do not survive a reboot.
    with (workflow / "workflow.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def _resume_authorized(paths, request_id):
    try:
        return _read(paths.resume)["id"] == request_id
    except FileNotFoundError:
        return False


def _released_pause(paths, workflow):
    if workflow_busy(workflow):
        return None
    try:
        request = _read(paths.request)
        lineage = _read(paths.state)
        workflow_state = _read(workflow / "state.json")
    except FileNotFoundError:
        return None
    if (lineage["state"] == workflow_state["state"] == "PAUSED"
            and lineage["pause"]["id"] == request["id"]
            and not _resume_authorized(paths, request["id"])):
        return lineage
    return None


def persist_shutdown_ready(paths, workflow):
    """Called under the registration lock, after the workflow lease ends."""
    lineage = _released_pause(paths, workflow)
    if lineage is None:
        return None
    progress = lineage["pause"]
    if "shutdown_ready_at" not in progress:
        if (paths.state.parent / "active-child.json").exists():
            raise RuntimeError("pause still has a supervised generation child")
        manifest = paths.snapshot_manifest(progress)
        if manifest is not None:
            for directory in (manifest.parent, manifest.parent.parent, manifest.parent.parent.parent):
                sync_directory(directory)
        # The supervisors returned after their process groups exited. Make
        # both state renames and their parent directories durable before
        # recording the timestamp used by the operator and the outbox.
        for directory in (paths.request.parent, paths.state.parent, paths.lineage,
                          paths.lineage.parent, workflow, workflow.parent):
            sync_directory(directory)
        now = time.time()
        elapsed = max(0., now - progress["requested_at"])
        progress.update(shutdown_ready_at=now, elapsed_seconds=elapsed,
                        target_exceeded=elapsed > TARGET_PAUSE_SECONDS,
                        deadline_exceeded=elapsed > MAX_PAUSE_SECONDS)
        atomic_write_json(paths.state, lineage, strict=True)
    else:
        sync_directory(paths.state.parent)
    return progress


@contextmanager
def shutdown_delivery_guard(owner_root, event):
    """Serialize a current shutdown notice with resume, including outbox retry."""
    if event.event_type != "RUN_STOPPED" or "shutdown_ready_at" not in event.payload:
        yield True
        return
    if owner_root.parent.name != "active":
        yield False
        return
    base = owner_root.parent.parent / "orchestration"
    job_id = owner_root.name
    if (owner_root / "runtime/original-state.json").exists():
        job_id += "-continue"
    workflow = base / "workflows" / job_id
    try:
        lock = (base / "jobs" / job_id / ".registration.lock").open("r")
    except FileNotFoundError:
        yield False
        return
    except OSError:
        yield None
        return
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None  # Publication or an operator command still owns the lock.
            return
        try:
            state = _released_pause(PausePaths(owner_root), workflow)
        except FileNotFoundError:
            state = None
        except (OSError, ValueError, KeyError):
            yield None
            return
        yield (state is not None and event.action_id == "pause:" + state["pause"]["id"]
               and state["pause"].get("shutdown_ready_at") == event.payload["shutdown_ready_at"])


def _request(operation, **fields):
    return dict(fields, operation=operation, id=uuid.uuid4().hex, requested_at=time.time())


def _receipt(state, pending, busy):
    stopped = state["state"] in {"PAUSED", "SOFT_STOPPED", "COMPLETED", "STOPPED"}
    confirmed = stopped and not busy and state.get("writer_lock_protocol") == 1
    acknowledged = state.get("acknowledged_request") if stopped else None
    return {"request_id": (pending or acknowledged or {}).get("id"),
            "pending_operation": (pending or {}).get("operation"),
            "stop_requested": bool(pending),
            "safe_to_shutdown": confirmed,
            "acknowledged_request_id": (acknowledged or {}).get("id") if confirmed else None}


def _komi_status(job, lineage):
    weights = job.get("self_play", {}).get("komi_schedule")
    if not weights:
        return {}
    from .board_mix import scheduled_komi
    origin = lineage["parent_checkpoint"]["generation"]
    done = lineage["last_committed_generation"] - origin
    active = lineage.get("active_generation")
    # Only committed generations contribute to totals. Partial shards may
    # be replayed from durable identities on the next execution attempt.
    if job["self_play"].get("komi_round"):
        count = job["training"]["games_per_iteration"] // len(weights)
        return {"komi_round": sorted(map(float, weights)),
                "games_by_komi": {key: done * count for key in weights}}
    key, counts = scheduled_komi(weights, done)
    playing = active is not None and active > origin + done
    following = scheduled_komi(weights, done + 1)[0] if playing else key
    return {"current_komi": float(key) if playing else None, "next_komi": float(following),
            "games_by_komi": {k: n * job["training"]["games_per_iteration"] for k, n in counts.items()}}


class RegisteredTraining:
    def __init__(self, payload, runs_root):
        job = registered_parameters(payload, runs_root)
        self.scratch = "offline_scratch" in job
        self.job_id = job["run_id"]
        self.job = job
        base = Path(runs_root).resolve() / job["topology"]
        self.plan = base / "orchestration" / "jobs" / self.job_id
        resolved = _read(self.plan / "resolved.json")
        if _read(self.plan / "parameters.json") != job:
            raise ValueError("parameters differ from registered job")
        spec = WorkflowSpec.from_dict(resolved["workflow"])
        lineage_id = self.job_id
        if "continue_sha256" in job.get("offline_scratch", {}):
            lineage_id = job["offline_scratch"]["arena"]["reference"].split("/")[0]
        if (spec.workflow_id != self.job_id or len(spec.steps) != 1
                or spec.steps[0].action != "continuous_training"
                or spec.steps[0].config["lineage_id"] != lineage_id):
            raise ValueError("pause requires an ordinary training job with a single continuous step")
        self.workflow = base / "orchestration" / "workflows" / self.job_id
        self.paths = PausePaths(base / "active" / lineage_id)
        manifest = _read(self.paths.lineage / "manifest.json")
        if (manifest["status"] != "ACTIVE" or manifest["lineage_id"] != lineage_id
                or manifest["topology"] != job["topology"]
                or execution_commit_from_lineage(self.paths.lineage) != _read(self.plan / "execution-commit.json")["commit"]):
            raise ValueError("lineage identity or execution pin differs from registered job")

    def busy(self):
        return workflow_busy(self.workflow)

    def status(self):
        busy = self.busy()
        lineage = _read(self.paths.state)
        workflow_state = _read(self.workflow / "state.json")
        workflow = workflow_state["state"]
        result = {"run_id": self.job_id, "state": lineage["state"], "controller_active": busy,
                  "pause_supported": lineage.get("pause_protocol") == 1,
                  "stage": lineage.get("active_phase"), "generation": lineage.get("active_generation")}
        result.update(_komi_status(self.job, lineage))
        if lineage["state"] == "PAUSED":
            result.update(lineage["pause"])
        try:
            request = _read(self.paths.request)
        except FileNotFoundError:
            request = None
        if request is not None:
            result.update(state="PAUSING", elapsed_seconds=round(time.time() - request["requested_at"], 3))
            if workflow == "PAUSED" and lineage["state"] == "PAUSED" and lineage["pause"]["id"] == request["id"]:
                result.update(lineage["pause"])
                if not busy and ("shutdown_ready_at" in lineage["pause"] or lineage["pause"].get("confirmation_published")):
                    result["state"] = "PAUSED"
        if workflow in {"FAILED", "STOPPED", "COMPLETED"}:
            result["state"] = workflow
            if (request is not None and workflow == "COMPLETED"
                    and workflow_state.get("acknowledged_request", {}).get("id") == request["id"]):
                result["id"] = request["id"]
            elif request is not None:
                result["error"] = "workflow ended before confirming the pause"
            return result
        if result["state"] == "RUNNING" and not busy:
            result["state"] = "INACTIVE"
        if lineage["state"] == "PAUSED":
            if self.resume_authorized(lineage["pause"]["id"]):
                result["state"] = "RESUMING"
            elif request is None:
                return dict(result, state="INACTIVE", error="paused workflow has no pause request")
        if self.scratch and result["state"] in {"RUNNING", "PAUSING"} and result["stage"] == "training":
            heartbeat = self.paths.lineage / "runtime/heartbeats/scratch.json"
            if heartbeat.exists():
                data = _read(heartbeat)
                result.update(stage=data["phase"], done=data["done"], total=data["total"])
        if result["state"] in {"RUNNING", "PAUSING"} and result["stage"] == "generation":
            heartbeat = self.paths.lineage / "runtime" / "heartbeats" / f"generation-{result['generation']:04d}.json"
            if heartbeat.exists():
                data = _read(heartbeat)
                result.update(stage=data.get("phase"), done=data.get("done"), total=data.get("total"))
        if result["state"] == "PAUSING":
            result["elapsed_seconds"] = max(0., time.time() - request["requested_at"])
            result["seconds_to_deadline"] = max(0, round(MAX_PAUSE_SECONDS - result["elapsed_seconds"], 1))
        if result["state"] in {"PAUSED", "PAUSING"}:
            result["target_exceeded"] = result["elapsed_seconds"] > TARGET_PAUSE_SECONDS
            result["deadline_exceeded"] = result["elapsed_seconds"] > MAX_PAUSE_SECONDS
        return result

    def resume_authorized(self, request_id):
        return _resume_authorized(self.paths, request_id)

    def authorize_resume(self):
        state = self.status()
        if not state["pause_supported"]:
            raise ValueError("the pinned controller does not implement cooperative pause")
        if state["state"] == "RUNNING" or (state["state"] == "RESUMING" and self.busy()):
            return state
        if state["state"] == "INACTIVE":
            lineage = _read(self.paths.state)
            previous = lineage.get("last_resume_id") or lineage.get("pause", {}).get("id")
            if previous and self.resume_authorized(previous):
                return None  # Reconcile a controller lost after consuming resume.
        if state["state"] == "PAUSING" and not state["controller_active"]:
            if persist_shutdown_ready(self.paths, self.workflow) is not None:
                state = self.status()
        if state["state"] not in {"PAUSED", "RESUMING"} or self.busy():
            raise ValueError("resume requires a durably paused workflow with no active controller")
        path = self.paths.snapshot_manifest(state)
        if path is not None:
            Snapshot.verified_payload(path, _read(path))
        atomic_write_json(self.paths.resume, {"id": state["id"]}, strict=True)
        return None

    @contextmanager
    def _admission(self):
        with (self.plan / ".registration.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with arena_boundary_lock(self.workflow):
                state = _read(self.workflow / "state.json")
                if pending_arena_stop(self.workflow, state) or pending_control(self.workflow, state):
                    raise ValueError("another operator request is pending")
                yield

    def stop(self):
        with self._admission():
            state = self.status()
            if state["state"] in {"SOFT_STOPPED", "STOPPED", "COMPLETED"}:
                return dict(state, workflow_id=self.job_id,
                            **_receipt(_read(self.workflow / "state.json"), None, state["controller_active"]))
            if state["state"] != "RUNNING" or not state["controller_active"]:
                raise ValueError("stop requires a running job")
            if not self.scratch and _read(self.workflow / "state.json").get("control_protocol") != 1:
                raise ValueError("this pinned workflow lacks operation boundary control")
            path = self.paths.request.with_name("soft-stop.json")
            if not path.exists():
                atomic_write_json(path, _request("stop"), strict=True)
            return {"run_id": self.job_id, "workflow_id": self.job_id, "state": "STOP_REQUESTED",
                    **_receipt(state, _read(path), True)}

    def pause(self, publish_confirmation):
        with self._admission():
            state = self.status()
            if not state["pause_supported"]:
                raise ValueError("the pinned controller does not implement cooperative pause")
            if state["state"] == "RUNNING":
                if self.paths.request.with_name("soft-stop.json").exists():
                    raise ValueError("a stop is already pending")
                atomic_write_json(self.paths.request, _request("pause"), strict=True)
            elif state["state"] not in {"PAUSING", "PAUSED"}:
                raise ValueError("pause requires a running or already paused workflow")
        next_report = 0.
        while True:
            state = self.status()
            if state.get("error"):
                raise RuntimeError(state["error"])
            if state["state"] == "COMPLETED" and state.get("id"):
                if not state["controller_active"]:
                    return state
                time.sleep(.25)
                continue
            if state["state"] in {"PAUSING", "PAUSED"} and not state["controller_active"]:
                publish_confirmation(self.paths, self.workflow, self.plan)
                state = self.status()
                if state["state"] == "PAUSED":
                    return state
            if state["state"] != "PAUSING" or not state["controller_active"]:
                raise RuntimeError("controller exited without confirming pause")
            if time.monotonic() >= next_report:
                print(json.dumps(state, sort_keys=True), file=sys.stderr, flush=True)
                next_report = time.monotonic() + 5
            time.sleep(0.25)


def arena_control(payload, runs_root, *, request_stop=False, operation=None):
    """Observe a registered workflow or request a stop before its next match."""

    job = registered_parameters(payload, runs_root)
    base = Path(runs_root).resolve() / job["topology"] / "orchestration"
    plan = base / "jobs" / job["run_id"]
    root = base / "workflows" / job["run_id"]
    if _read(plan / "parameters.json") != job:
        raise ValueError("parameters differ from registered job")
    spec = WorkflowSpec.from_dict(_read(plan / "resolved.json")["workflow"])
    if spec.workflow_id != job["run_id"] or spec.topology != job["topology"]:
        raise ValueError("registered workflow identity mismatch")
    if _read(root / "state.json").get("arena_stop_protocol") != 2:
        raise ValueError("this pinned workflow does not support stop-after-arena")
    with arena_boundary_lock(root):
        state = _read(root / "state.json")
        if state["spec_fingerprint"] != spec.fingerprint:
            raise ValueError("registered workflow spec mismatch")
        busy = workflow_busy(root)
        active = state.get("active_arena")
        request = pending_arena_stop(root, state)
        control = pending_control(root, state)
        training = None
        komi = {}
        if (len(spec.steps) == 1 and spec.steps[0].action == "continuous_training"
                and spec.steps[0].config.get("lineage_id")):
            paths = PausePaths(base.parent / "active" / spec.steps[0].config["lineage_id"])
            if "komi_schedule" in job.get("self_play", {}) and paths.state.is_file():
                komi = _komi_status(job, _read(paths.state))
            if state["state"] == "RUNNING":
                training = paths.training_request()
                if training and (operation or request_stop):
                    raise ValueError("another operator request is pending")
        if operation is not None and state["state"] not in {"SOFT_STOPPED", "COMPLETED", "PAUSED", "STOPPED"}:
            if state.get("control_protocol") != 1:
                if not active or operation != "stop":
                    raise ValueError("this pinned workflow lacks operation boundary control")
                request_stop = True
            elif not busy or state["state"] != "RUNNING":
                raise ValueError("control requires a running workflow")
            elif request or (control and control["operation"] != operation):
                raise ValueError("another operator request is pending")
            elif not control:
                control = _request(operation, spec_fingerprint=spec.fingerprint)
                atomic_write_json(root / "runtime/control.json", control, strict=True)
        if request_stop and control:
            raise ValueError("another operator request is pending")
        if request_stop and state["state"] not in {"SOFT_STOPPED", "COMPLETED"}:
            if state["state"] != "RUNNING" or not busy or not active:
                raise ValueError("stop-after-arena requires an active Arena")
            if request is None:
                request = _request("stop-after-arena", spec_fingerprint=spec.fingerprint, match=active)
                atomic_write_json(root / "runtime" / "stop-after-arena.json", request, strict=True)
        return {"workflow_id": spec.workflow_id, "state": state["state"], **komi,
                "controller_active": busy, **_receipt(state, control or request or training, busy),
                "error": state.get("failure"),
                "boundary": "after Arena and selection" if active else "between committed operations",
                "current_step": next((k for k, v in state["steps"].items() if v["status"] == "RUNNING"), None),
                "last_started": state.get("last_started"), "last_arena": state.get("last_arena", False),
                "completed_comparisons": sum(sum(matches.values())
                                             for matches in state.get("completed_arenas", {}).values())}


def arena_control_active(payload, runs_root):
    """Route nested Arena stops and resumes using the registered controller state."""
    job = registered_parameters(payload, runs_root)
    path = (Path(runs_root) / job["topology"] / "orchestration" /
            "workflows" / job["run_id"] / "state.json")
    if not path.is_file():
        return False
    state = _read(path)
    return state.get("arena_stop_protocol") == 2 and (
        bool(state.get("active_arena")) or
        (state["state"] == "SOFT_STOPPED") or
        (state["state"] == "PAUSED" and state.get("boundary_control")))


def workflow_control(payload, runs_root, operation, publish_confirmation):
    """Use snapshots for single training actions and commit boundaries elsewhere."""
    from .execution_permit import require_job_entry
    require_job_entry()
    job = registered_parameters(payload, runs_root)
    plan = Path(runs_root).resolve() / job["topology"] / "orchestration/jobs" / job["run_id"]
    root = plan.parent.parent / "workflows" / job["run_id"]
    if operation == "status":
        if _read(plan / "parameters.json") != job:
            raise ValueError("parameters differ from registered job")
        state = _read(root / "state.json") if (root / "state.json").is_file() else {}
        if not state:
            return {"workflow_id": job["run_id"], "state": "REGISTERED",
                    "controller_active": (root / "workflow.lock").exists() and workflow_busy(root)}
        if state.get("workflow_id") != job["run_id"] or state.get("topology") != job["topology"]:
            raise ValueError("workflow state identity mismatch")
        if state.get("arena_stop_protocol") != 2:
            return {"workflow_id": job["run_id"], "state": state["state"],
                    "controller_active": (root / "workflow.lock").exists() and workflow_busy(root),
                    "control_protocol": "legacy", "current_step": next(
                        (k for k, v in state["steps"].items() if v["status"] == "RUNNING"), None)}
    spec = WorkflowSpec.from_dict(_read(plan / "resolved.json")["workflow"])
    single = "sequence" not in job and len(spec.steps) == 1 and spec.steps[0].action == "continuous_training"
    if single and operation == "status":
        lineage = spec.steps[0].config["lineage_id"]
        if not PausePaths(plan.parents[2] / "active" / lineage).state.is_file():
            return arena_control(payload, runs_root)
    if operation == "stop-after-arena":
        return arena_control(payload, runs_root, request_stop=True)
    if not single or (arena_control_active(payload, runs_root)
                      and (operation == "status" or _read(root / "state.json").get("boundary_control"))):
        return arena_control(payload, runs_root, operation=None if operation == "status" else operation)
    control = RegisteredTraining(payload, runs_root)
    if operation == "stop":
        return control.stop()
    result = control.pause(publish_confirmation) if operation == "pause" else control.status()
    state = _read(root / "state.json")
    pending = control.paths.training_request() if result["state"] in {"RUNNING", "PAUSING"} else None
    result.update(workflow_id=control.job_id, **_receipt(state, pending, result["controller_active"]))
    if result["state"] in {"PAUSING", "RESUMING"}:
        result.update(safe_to_shutdown=False, acknowledged_request_id=None)
    if state.get("failure"):
        result["error"] = state["failure"]
    return result
