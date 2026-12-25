import json
from types import SimpleNamespace

import pytest

from gocube_golden import process_supervision
from gocube_golden.orchestrator_v2.workflow import WorkflowError

from gocube_golden.orchestrator_v2 import operator_recovery
from gocube_golden.process_supervision import atomic_write_json
from test_operator_rollover import legacy, parent


@pytest.mark.parametrize(("valid_failure", "group_alive"), [(True, False), (False, False), (True, True)])
def test_reopens_only_failed_missing_git_runtime_after_checkouts_are_ready(legacy, monkeypatch, valid_failure, group_alive):
    old = legacy.old
    lineage = legacy.lineage
    workflow = legacy.workflow
    saved = json.loads((lineage / "runtime/state.json").read_text())
    saved.update(state="RUNNING", active_phase="generation", active_generation=200)
    atomic_write_json(lineage / "runtime/state.json", saved)
    (lineage / "control/soft-stop.json").unlink()
    child_path = lineage / "runtime/active-child.json"
    child = {"process_group": 941, "execution_id": "legacy-run:generation:200"}
    atomic_write_json(child_path, child)
    # The lifecycle lock and recovery itself both probe this recorded group.
    # Model the OS boundary, not one imported alias: a CI runner can have a
    # genuine group with the fixture's number. No actual signal is sent.
    probes = []
    def probe_group(pgid, sig):
        assert (pgid, sig) == (child["process_group"], 0)
        probes.append(pgid)
        if not group_alive:
            raise ProcessLookupError
    monkeypatch.setattr(process_supervision.os, "killpg", probe_group)
    state = workflow._load_or_create()
    record = state["steps"]["training"]
    error = {"type": "RuntimeIntegrityError", "message": (
        f"cannot create immutable runtime worktree for {old}: "
        "'/tmp/worktree' is a missing but already registered worktree"
        if valid_failure else "pinned checkout changed")}
    state.update(state="FAILED", failure=error["message"])
    record.update(status="FAILED", error=error)
    workflow._persist(state)
    original = workflow.state_path.read_bytes()
    called = []

    class RuntimeManager:
        def __init__(self, root):
            self.root = root

        def ensure(self, commit):
            assert commit == old
            assert workflow.state_path.read_bytes() == original
            called.append(self.root)
            return SimpleNamespace(path=self.root / "runtime", commit=commit)

    monkeypatch.setattr(operator_recovery, "ImmutableRuntimeManager", RuntimeManager)
    kwargs = {"spec": workflow.spec, "runs_root": legacy.root, "repo_root": legacy.root, "commit": old}
    if group_alive:
        with pytest.raises(WorkflowError, match="unresolved supervised child"):
            operator_recovery.recover_generation_runtime(**kwargs)
        assert probes and not called
        assert workflow.state_path.read_bytes() == original
        return
    if not valid_failure:
        with pytest.raises(ValueError, match="recorded workflow failure"):
            operator_recovery.recover_generation_runtime(**kwargs)
        assert not called
        assert workflow.state_path.read_bytes() == original
        return
    recovered = operator_recovery.recover_generation_runtime(**kwargs)
    assert called == [legacy.root, recovered.path]
    new = workflow._load_or_create()
    assert new["state"] == "RUNNING" and new["steps"]["training"]["status"] == "PENDING"
    assert new["steps"]["training"]["attempts"] == record["attempts"]
    assert new["events"][-1]["error"] == error
    assert json.loads(child_path.read_text()) == child
    assert json.loads((lineage / "runtime/state.json").read_text()) == saved
