"""Request and observe cooperative pauses of registered ordinary training jobs."""
from __future__ import annotations

import fcntl
import json
import re
from pathlib import Path
import sys
import time
import uuid

from ..provenance import file_sha256
from ..process_supervision import atomic_write_json
from .immutable_runtime import execution_commit_from_lineage
from .operator_job import parse_job
from .pause import MAX_PAUSE_SECONDS, PausePaths, Snapshot
from .workflow import WorkflowSpec


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RegisteredTraining:
    def __init__(self, payload, runs_root):
        job = parse_job(payload)
        self.job_id = job["run_id"]
        base = Path(runs_root).resolve() / job["topology"]
        self.plan = base / "orchestration" / "jobs" / self.job_id
        if _read(self.plan / "parameters.json") != job:
            raise ValueError("parameters differ from registered job")
        spec = WorkflowSpec.from_dict(_read(self.plan / "resolved.json")["workflow"])
        if (spec.workflow_id != self.job_id or len(spec.steps) != 1
                or spec.steps[0].action != "continuous_training"
                or spec.steps[0].config["lineage_id"] != self.job_id):
            raise ValueError("pause requires an ordinary training job with a single continuous step")
        self.workflow = base / "orchestration" / "workflows" / self.job_id
        self.paths = PausePaths(base / "active" / self.job_id)
        manifest = _read(self.paths.lineage / "manifest.json")
        if (manifest["status"] != "ACTIVE" or manifest["lineage_id"] != self.job_id
                or manifest["topology"] != job["topology"]
                or execution_commit_from_lineage(self.paths.lineage) != _read(self.plan / "execution-commit.json")["commit"]):
            raise ValueError("lineage identity or execution pin differs from registered job")

    def busy(self):
        # Unlike PIDs and timestamps, kernel locks do not survive a reboot.
        with (self.workflow / "workflow.lock").open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def status(self):
        busy = self.busy()
        lineage = _read(self.paths.state)
        workflow = _read(self.workflow / "state.json")["state"]
        result = {"run_id": self.job_id, "state": lineage["state"], "controller_active": busy,
                  "pause_supported": lineage.get("pause_protocol") == 1,
                  "stage": lineage.get("active_phase"), "generation": lineage.get("active_generation")}
        if lineage["state"] == "PAUSED":
            result.update(lineage["pause"])
        if self.paths.request.exists():
            try:
                request = _read(self.paths.request)
            except FileNotFoundError:  # Controller consumed a concurrent resume.
                return self.status()
            result.update(state="PAUSING", elapsed_seconds=round(time.time() - request["requested_at"], 3))
            if workflow == "PAUSED" and lineage["state"] == "PAUSED" and lineage["pause"]["id"] == request["id"]:
                result.update(lineage["pause"])
                if not busy and lineage["pause"].get("confirmation_published"):
                    result["state"] = "PAUSED"
        if workflow in {"FAILED", "STOPPED", "COMPLETED"}:
            result["state"] = workflow
            if self.paths.request.exists():
                result["error"] = "workflow ended before confirming the pause"
            return result
        if result["state"] == "RUNNING" and not busy:
            result["state"] = "INACTIVE"
        if lineage["state"] == "PAUSED" and self.resume_authorized(lineage["pause"]["id"]):
            result["state"] = "RESUMING"
        if result["state"] in {"RUNNING", "PAUSING"} and result["stage"] == "generation":
            heartbeat = self.paths.lineage / "runtime" / "heartbeats" / f"generation-{result['generation']:04d}.json"
            if heartbeat.exists():
                data = _read(heartbeat)
                result.update(stage=data.get("phase"), done=data.get("done"), total=data.get("total"))
        if result["state"] == "PAUSING":
            result["elapsed_seconds"] = time.time() - request["requested_at"]
            result["seconds_to_deadline"] = max(0, round(MAX_PAUSE_SECONDS - result["elapsed_seconds"], 1))
        if result["state"] in {"PAUSED", "PAUSING"} and not 0 <= result["elapsed_seconds"] <= MAX_PAUSE_SECONDS:
            result["error"] = f"{MAX_PAUSE_SECONDS // 60}-minute pause deadline exceeded"
        return result

    def resume_authorized(self, request_id):
        receipt = self.paths.resume
        return receipt.exists() and _read(receipt)["id"] == request_id

    def authorize_resume(self):
        state = self.status()
        if not state["pause_supported"]:
            raise ValueError("the pinned controller does not implement cooperative pause")
        if state["state"] == "RUNNING" or (state["state"] == "RESUMING" and self.busy()):
            return state
        if state["state"] == "INACTIVE":
            previous = _read(self.paths.state).get("pause", {})
            if previous and self.resume_authorized(previous["id"]):
                return None  # Reconcile a controller lost after consuming resume.
        if state["state"] not in {"PAUSED", "RESUMING"} or self.busy():
            raise ValueError("resume requires a durably paused workflow with no active controller")
        ref = state.get("snapshot")
        if ref is not None:
            stage = ref["stage"]
            if stage != "training" and not re.fullmatch(r"selfplay-[0-9]+", stage):
                raise ValueError("invalid pause snapshot stage")
            path = self.paths.snapshot(state["generation"], stage) / "manifest.json"
            if file_sha256(path) != ref["manifest_sha256"]:
                raise ValueError("confirmed pause manifest differs from saved lineage state")
            Snapshot.verified_payload(path, _read(path))
        atomic_write_json(self.paths.resume, {"id": state["id"]})
        return None

    def pause(self):
        with (self.plan / ".registration.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.status()
            if not state["pause_supported"]:
                raise ValueError("the pinned controller does not implement cooperative pause")
            if state["state"] == "RUNNING":
                atomic_write_json(self.paths.request, {"id": uuid.uuid4().hex, "requested_at": time.time()})
            elif state["state"] not in {"PAUSING", "PAUSED"}:
                raise ValueError("pause requires a running or already paused workflow")
        next_report = 0.
        while True:
            state = self.status()
            if state.get("error"):
                raise RuntimeError(state["error"])
            if state["state"] == "PAUSED":
                return state
            if state["state"] != "PAUSING" or not state["controller_active"]:
                raise RuntimeError("controller exited without confirming pause")
            if time.monotonic() >= next_report:
                print(json.dumps(state, sort_keys=True), file=sys.stderr, flush=True)
                next_report = time.monotonic() + 5
            time.sleep(0.25)
