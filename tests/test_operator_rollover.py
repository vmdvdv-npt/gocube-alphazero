import fcntl
import json
from types import SimpleNamespace

import pytest

from gocube_golden.orchestrator_v2 import operator_job, operator_pause_audit, operator_rollover
from gocube_golden.orchestrator_v2.contracts import EffectiveConfig
from gocube_golden.orchestrator_v2.workflow import WorkflowError, WorkflowRunner, WorkflowSpec
from gocube_golden.process_supervision import atomic_write_json
from test_orchestrator_operator_job import parent


@pytest.fixture
def legacy(parent, tmp_path, monkeypatch):
    raw = {"schema": operator_job.SCHEMA, "run_id": "legacy-run", "parent": "source/update-2400",
           "training": {"iterations": None}, "self_play": {"tree_reuse": True}}
    validated = {"parameters": operator_job.parse_job(raw), "resolved": operator_job.compile_job(raw, default_daoqi=False)}
    spec = WorkflowSpec.from_dict(validated["resolved"]["workflow"])
    config = EffectiveConfig.from_dict(spec.steps[0].config["effective_config"])
    base = tmp_path / "torus9"
    plan = base / "orchestration" / "jobs" / spec.workflow_id
    lineage = base / "active" / spec.workflow_id
    root = base / "orchestration" / "workflows" / spec.workflow_id
    old, new = "a" * 40, "b" * 40
    ref = {**parent.ref.to_dict(), "lineage_id": spec.workflow_id, "generation": 199, "checkpoint_id": "M199"}
    result = {"state": "SOFT_STOPPED", "checkpoint": ref, "lineage_root": str(lineage)}
    workflow = WorkflowRunner(spec, root=root, handlers={"continuous_training": lambda **_: result})
    # Pre-resume controllers marked the step complete even on a soft stop.
    state = workflow.run()
    assert state["state"] == "SOFT_STOPPED"
    state["state"] = state["steps"]["training"]["status"] = "COMPLETED"
    workflow._persist(state)
    for name, value in (("parameters.json", validated["parameters"]),
                        ("resolved.json", validated["resolved"]), ("execution-commit.json", {"commit": old})):
        atomic_write_json(plan / name, value)
    (plan / ".registration.lock").touch()
    atomic_write_json(lineage / "manifest.json", {
        "status": "ACTIVE", "topology": "torus9", "lineage_id": spec.workflow_id,
        "config_fingerprint": config.fingerprint, "git_commit": old, "execution_code_commit": old,
    })
    atomic_write_json(lineage / "runtime/state.json", {
        "state": "SOFT_STOPPED", "current_checkpoint": ref, "last_committed_generation": 199,
        "soft_stop_requested": True, "effective_config_fingerprint": config.fingerprint,
        "parent_checkpoint": parent.ref.to_dict(),
    })
    atomic_write_json(lineage / "control/soft-stop.json", {"reason": "test"})
    monkeypatch.setattr(operator_rollover, "capture_code_identity", lambda _: SimpleNamespace(
        git_commit_sha=new, git_tree_sha="c" * 40, working_tree_clean=True))
    monkeypatch.setattr(operator_rollover, "_verify_checkpoint", lambda *_: 1234)
    return SimpleNamespace(validated=validated, plan=plan, lineage=lineage, workflow=workflow,
                           old=old, new=new, ref=ref, root=tmp_path)


def _rollover(legacy, *, check_only=False):
    return operator_rollover.rollover_legacy_job(legacy.validated, runs_root=legacy.root,
        repo_root=legacy.root, from_commit=legacy.old, check_only=check_only)


def _json(path):
    return json.loads(path.read_text())


def test_rollover_read_only_and_refuses_live_workflow(legacy):
    state = legacy.workflow.state_path.read_bytes()
    assert _rollover(legacy, check_only=True)["state"] == "VALIDATED"
    assert _json(legacy.plan / "execution-commit.json") == {"commit": legacy.old}
    assert legacy.workflow.state_path.read_bytes() == state
    assert not (legacy.plan / "execution-rollover.json").exists()
    with legacy.workflow.lock_path.open("r") as live:
        fcntl.flock(live, fcntl.LOCK_EX)
        with pytest.raises(WorkflowError, match="another coordinator"):
            _rollover(legacy)


@pytest.mark.parametrize("interruption", ["lineage-pin", "completion-receipt"])
def test_rollover_recovers_without_losing_the_training_boundary(legacy, monkeypatch, interruption):
    lineage_state = legacy.lineage / "runtime/state.json"
    original_state = lineage_state.read_bytes()
    write_text = operator_rollover.atomic_write_text
    write_json = operator_rollover.atomic_write_json

    def interrupt_lineage(path, value, **kwargs):
        if path == legacy.lineage / "manifest.json":
            raise OSError("interrupted")
        write_text(path, value, **kwargs)

    def interrupt_receipt(path, value, **kwargs):
        if value.get("state") == "COMPLETED":
            raise OSError("interrupted")
        write_json(path, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(operator_rollover,
                      "atomic_write_text" if interruption == "lineage-pin" else "atomic_write_json",
                      interrupt_lineage if interruption == "lineage-pin" else interrupt_receipt)
        with pytest.raises(OSError, match="interrupted"):
            _rollover(legacy)
    with pytest.raises(ValueError, match="rollover is pending"):
        operator_rollover.require_completed_rollover(legacy.plan)
    receipt = _rollover(legacy)
    assert receipt == _rollover(legacy)
    assert receipt["checkpoint"] == legacy.ref and receipt["optimizer_update"] == 1234
    assert _json(legacy.plan / "execution-commit.json") == {"commit": legacy.new}
    manifest = _json(legacy.lineage / "manifest.json")
    assert manifest["execution_code_commit"] == legacy.new
    assert manifest["lineage_initial_git_commit"] == legacy.old
    assert len(manifest["code_revision_history"]) == 1
    operator_rollover.require_completed_rollover(legacy.plan)
    state = _json(legacy.workflow.state_path)
    record = state["steps"]["training"]
    assert record["status"] == "PENDING" and record["attempts"] == 1
    assert record["outputs"]["checkpoint"] == legacy.ref
    assert len([event for event in state["events"] if event["status"] == "EXECUTION_ROLLOVER"]) == 1
    assert lineage_state.read_bytes() == original_state


def test_cuda_audit_requires_inactive_job_and_free_gpu(legacy, tmp_path, monkeypatch):
    runs = legacy.root
    output = tmp_path.parent / f"{tmp_path.name}-cuda"
    def launch_worker(*_):
        pytest.fail("started CUDA")

    monkeypatch.setattr(operator_pause_audit, "_run_stage", lambda **_: pytest.fail("started CUDA"))
    monkeypatch.setattr(operator_pause_audit, "_require_free_gpu", lambda: pytest.fail("queried GPU"))
    with legacy.workflow.lock_path.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="inactive registered job"):
            operator_pause_audit.audit_registered_job(legacy.validated, runs_root=runs, output=output,
                                                     repo_root=runs, commit=legacy.new, launch_worker=launch_worker)

    def busy():
        raise RuntimeError("GPU busy")

    monkeypatch.setattr(operator_pause_audit, "_require_free_gpu", busy)
    with pytest.raises(RuntimeError, match="GPU busy"):
        operator_pause_audit.audit_registered_job(legacy.validated, runs_root=runs, output=output,
                                                 repo_root=runs, commit=legacy.new, launch_worker=launch_worker)
    assert not output.exists()


def test_cuda_trajectory_identity_excludes_only_code_provenance():
    a = {"game_id": "audit-0000", "git_commit": "old", "git_tree": "old", "git_worktree_clean": True,
         "moves": [7, "PASS"], "pi": [1., 0.]}
    b = {**a, "git_commit": "new", "git_tree": "new"}
    assert operator_pause_audit._trajectory_digest([a]) == operator_pause_audit._trajectory_digest([b])
    b["pi"] = [0.9, 0.1]
    assert operator_pause_audit._trajectory_digest([a]) != operator_pause_audit._trajectory_digest([b])
