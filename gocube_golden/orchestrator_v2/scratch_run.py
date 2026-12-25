"""Scratch branch of the continuous workflow action. All compute stays in supervised children."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl

from ..process_supervision import atomic_write_json, read_json
from ..provenance import sha256_fingerprint
from ..run_storage import ensure_lineage_layout
from ..torus9_m137_5ch import MLV_ARCHITECTURE_ID, MLV_ARCHITECTURE_IDS
from .execution_permit import require_engine_execution
from .immutable_runtime import resolve_execution_commit
from .operator_job import _arena_step
from .pause import PausePaths, watch_pause
from .production_generation import ProductionTrainOne
from .scratch_data import immutable_json
from .scratch_training import notify
from .supervisor import SupervisorV2, supervision_policy_for


def lineage(plan, resolver, commit):
    base = resolver.runs_root / "torus9"
    name = plan["lineage_id"]
    root = base / "active" / name
    if (base / "archive" / name).exists():
        raise ValueError("cannot resume or replace an archived lineage")
    expected = {"topology": "torus9", "lineage_id": name, "status": "ACTIVE",
                "parent_checkpoint": None, "git_commit": commit, "mode": "offline_scratch",
                "config_fingerprint": sha256_fingerprint(plan)}
    if plan["offline_scratch"].get("architecture_id") in MLV_ARCHITECTURE_IDS:
        expected["parent_checkpoint"] = plan.get("initial")
    if "continuation" in plan:
        previous = read_json(root / "manifest.json")
        info = plan["continuation"]
        if previous.get("continuation"):
            if (previous["continuation"] != info or previous["execution_code_commit"] != commit
                    or previous["config_fingerprint"] != expected["config_fingerprint"]):
                raise ValueError("different continuation already registered")
            return root
        state = read_json(PausePaths(root).state)
        if (state["state"] != "COMPLETED" or state["checkpoint"] != plan["reference"]
                or any(previous.get(k) != v for k, v in info["identity"].items())
                or (root / "runtime/pending.json").exists()):
            raise ValueError("scratch lineage is not ready for continuation")
        immutable_json(root / "runtime/original-state.json", state)
        previous.update(continuation=info, continuation_parent=plan["reference"],
                        lineage_initial_git_commit=previous["git_commit"],
                        execution_code_commit=commit, config_fingerprint=expected["config_fingerprint"])
        atomic_write_json(root / "manifest.json", previous, strict=True)
        return root
    if root.exists():
        previous = read_json(root / "manifest.json")
        if any(previous.get(k) != v for k, v in expected.items()):
            raise ValueError("scratch lineage configuration, status or code pin mismatch")
    manifest = {**expected, "created_at": datetime.now(timezone.utc).isoformat(),
                "sources": plan["sources"], "initial_checkpoint": plan.get("initial"),
                "checkpoint_hashes": {}, "dataset_fingerprint": None, "split_fingerprint": None}
    return ensure_lineage_layout(root, manifest=manifest, extra_directories=("runtime", "control"),
                                 include_data=False)


def supervised(plan, root, index, adapter, commit):
    runtime = adapter.runtime_manager.ensure(commit)
    history = read_json(PausePaths(root).state)["arenas"]
    request = {"schema": "gocube-torus9-offline-scratch-v1",
               "completed_arena": history[-1]["step"] if history else 0,
               "plan": plan, "index": index, "commit": commit, "runs_root": str(adapter.resolver.runs_root)}
    path = root / f"runtime/requests/scratch-{index}.json"
    result = root / f"runtime/results/scratch-{index}.json"
    heartbeat = root / "runtime/heartbeats/scratch.json"
    immutable_json(path, request)
    command = [adapter.python_executable, "-m", "gocube_golden.orchestrator_v2.generation_child",
               "--request", str(path), "--result", str(result)]

    def launch(child):
        return adapter.launch_training_worker(command=command, runtime=runtime,
                                              run_id=root.name, attempt=child.attempt)

    supervisor = SupervisorV2(root, execution_id=f"{root.name}:scratch:{index}",
                              liveness_path=heartbeat, progress_path=heartbeat,
                              command=command, launcher=launch, cwd=runtime.path,
                              completion_check=result.is_file, wait_for_descendants=True,
                              policy=supervision_policy_for(plan, "generation"))
    if result.exists() and not supervisor.active_child_path.exists():
        status = supervisor.reconcile_completed_execution()
    else:
        status = supervisor.run_once()
    if not status.success:
        raise RuntimeError(f"scratch supervisor stopped: {status.reason}")
    saved = read_json(result)
    if saved["request_sha"] != sha256_fingerprint(request):
        raise ValueError("scratch result request mismatch")
    outcome = saved["outcome"]
    adapter.resolver.checkpoint(outcome["checkpoint"])
    return outcome


def run(plan, resolver, *, sink_factory, arena_action, worker=supervised):
    require_engine_execution("offline scratch", action="training", topology="torus9")
    adapter = ProductionTrainOne(resolver=resolver)
    commit = resolve_execution_commit(adapter.repo_root, "HEAD")
    root = lineage(plan, resolver, commit)
    sink = sink_factory(root)
    paths = PausePaths(root)
    cfg = plan["offline_scratch"]
    state = read_json(paths.state) if paths.state.exists() else {
        "state": "RUNNING", "pause_protocol": 1, "index": 0, "arenas": [],
        "active_phase": "preparation", "active_generation": 0}

    continuation = plan.get("continuation")
    if continuation and not state.get("continuation"):
        state = {"state": "RUNNING", "pause_protocol": 1, "index": state["index"] + 1,
                 "continuation": continuation["job"], "arenas": [], "active_phase": "preparation",
                 "active_generation": continuation["best"]["step"], "checkpoint": plan["reference"]}

    def persist(**changes):
        state.update(changes)
        atomic_write_json(paths.state, state, strict=True)

    def result():
        return {"state": state["state"], "lineage_root": str(root),
                "checkpoint": state.get("checkpoint"), "optimizer_steps": state["active_generation"]}

    def pause(request, stage, step, index):
        persist(state="PAUSED", index=index,
                pause={**request, "stage": stage, "generation": step, "offline_scratch": True,
                       "completed_games": 0, "saved_games": 0})

    if state["state"] in ("COMPLETED", "STOPPED"):
        return result()
    stop_path = root / "control/soft-stop.json"

    def stop(step, index):
        persist(state="SOFT_STOPPED", index=index, active_phase="stopped")
        notify(sink, root, "RUN_STOPPED", f"stop:{index}", reason=f"Stopped after {step} updates")
        return result()

    if state["state"] == "SOFT_STOPPED":
        resolver.checkpoint(state["checkpoint"])
        from .workflow import recovering_training_stop
        if recovering_training_stop(stop_path):
            return result()
        stop_path.unlink(missing_ok=True)
        persist(state="RUNNING")
    if state["state"] == "PAUSED":
        request = state["pause"]
        if not paths.resume.exists() or read_json(paths.resume)["id"] != request["id"]:
            return result()
        resolver.checkpoint(state["checkpoint"])
        if paths.request.exists():
            if read_json(paths.request)["id"] != request["id"]:
                raise ValueError("scratch pause request changed")
            paths.consume_request()
        persist(state="RUNNING", last_resume_id=request["id"])
    try:
        with watch_pause(paths) as observed:
            while True:
                persist(active_phase="training")
                outcome = worker(plan, root, state["index"], adapter, commit)
                step = outcome["step"]
                kind = outcome["state"]
                checkpoint = outcome["checkpoint"]
                persist(active_generation=step, checkpoint=checkpoint)
                if kind == "STOPPED":
                    return stop(step, state["index"] + 1)
                if kind == "THERMAL_PAUSED":
                    from .operator_pause import _request
                    job_id = continuation["job"] if continuation else root.name
                    registration = root.parents[1] / "orchestration/jobs" / job_id / ".registration.lock"
                    with registration.open("r") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        if stop_path.exists():
                            return stop(step, state["index"] + 1)
                        request = paths.boundary_request()
                        if request is None:
                            request = _request("pause", thermal=outcome["thermal"])
                            atomic_write_json(paths.request, request, strict=True)
                        pause({**request, "thermal": outcome["thermal"]},
                              outcome["thermal"]["reason"], step, state["index"] + 1)
                    return result()
                if kind == "PAUSED":
                    request = observed()
                    if not request:
                        raise ValueError("missing operator pause request")
                    pause(request, "training", step, state["index"] + 1)
                    return result()
                if kind not in ("ARENA", "COMPLETED"):
                    raise ValueError("unknown worker result")
                if stop_path.exists() and "arena" in cfg:
                    # Resume the same receipt before admitting the pending Arena.
                    return stop(step, state["index"])
                arenas = state["arenas"]
                if "arena" in cfg:
                    if paths.request.exists():
                        # Keep the completed worker receipt. Resume reuses it
                        # before scheduling the pending evaluation.
                        pause(read_json(paths.request), "before arena", step, state["index"])
                        return result()
                    persist(active_phase="arena")
                    candidate = resolver.checkpoint(checkpoint)
                    reference = resolver.checkpoint(plan["reference"])
                    item = dict(cfg["arena"], id="final" if kind == "COMPLETED" else f"step-{step}")
                    action = _arena_step({"run_id": continuation["job"] if continuation else root.name}, item, candidate, reference, None, execution_commit=None)
                    evaluation = arena_action(config=action["config"])
                    arenas = [*arenas, {"step": step, "phase": item["id"], "result": evaluation}]
                if kind == "ARENA":
                    persist(index=state["index"] + 1, arenas=arenas)
                    if paths.request.exists():
                        pause(read_json(paths.request), "arena completed", step, state["index"])
                        return result()
                    if stop_path.exists():
                        return stop(step, state["index"])
                    continue
                report = {**outcome, "optimizer_steps": step, "processed_positions": step * cfg["batch_size"],
                          "best_checkpoint": checkpoint, "arenas": arenas}
                if continuation:
                    updates = step - continuation["best"]["step"]
                    report.update(optimizer_steps=updates, processed_positions=updates * cfg["batch_size"],
                                  continuation_parent=plan["reference"])
                immutable_json(root / ("continuation/report.json" if continuation else "report.json"), report)
                persist(state="COMPLETED", active_phase="completed", arenas=arenas)
                notify(sink, root, "RUN_COMPLETED", "completed", reason=outcome["finished"],
                       checkpoint=checkpoint["checkpoint_id"])
                return result()
    except Exception as exc:
        persist(state="FAILED", error=type(exc).__name__)
        notify(sink, root, "RUN_FAILED", f"failed:{state['index']}", error=type(exc).__name__)
        raise
