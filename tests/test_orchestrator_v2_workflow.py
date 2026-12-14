from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gocube_golden.orchestrator_v2.execution_permit import (
    DEFAULT_PERMIT_TTL_SECONDS,
    PERMIT_ENV,
    _child_execution_permit,
    _production_authority,
)
import gocube_golden.orchestrator_v2.execution_permit as execution_permit
from gocube_golden.orchestrator_v2.supervisor import supervision_policy_for
from gocube_golden.orchestrator_v2.workflow import (
    WorkflowControllerLease,
    WorkflowError,
    WorkflowRunner,
    WorkflowSpec,
)
from gocube_golden.orchestrator_v2.production_entrypoint import _continuous_config
from tools.arena_profiles import get_profile


def test_supervision_overrides_validate_all_actions():
    policy = supervision_policy_for({"supervision": {
        "default": {"max_retries": 1}, "arena": {"progress_timeout_seconds": 90.0},
    }}, "arena")
    assert policy.max_retries == 1 and policy.progress_timeout_seconds == 90.0
    with pytest.raises(ValueError, match="unsupported"):
        supervision_policy_for({"supervision": {"arena": {"typo": 1}}}, "generation")
    with pytest.raises(ValueError, match="conflicting"):
        supervision_policy_for({"supervision": {"default": {}, "max_retries": 1}}, "generation")


@pytest.mark.parametrize("search", [{"historical_whitelist": True}, {"temperature": 1.0}])
def test_workflow_rejects_unsupported_search(search):
    with pytest.raises(ValueError):
        WorkflowSpec.from_dict({"workflow_id": "bad", "topology": "torus9", "steps": [
            {"step_id": "a", "action": "arena", "config": {"arena_config": {"search": search}}}
        ]})


def test_workflow_controller_lease_is_durable_and_cleans_up_its_own_token(tmp_path: Path) -> None:
    root = tmp_path / "workflow"
    with WorkflowControllerLease(root, "durable-workflow"):
        record = json.loads(
            (root / "runtime" / "controller.json").read_text(encoding="utf-8")
        )
        assert record["schema"] == "gocube-orchestrator-v2-controller-v1"
        assert record["workflow_id"] == "durable-workflow"
        assert record["pid"] == os.getpid()
        assert record["process_group"] == os.getpgid(os.getpid())
    assert not (root / "runtime" / "controller.json").exists()


def test_torus_search_parameters_are_evaluation_owned() -> None:
    profile = get_profile(
        "torus9|komi=2.5|simulations=256|cpuct=2.0|fpu=-0.25|watchdog=777|5ch"
    )
    contract = profile.scientific_contract(type("Config", (), {"games": 2})())
    assert contract["simulations"] == 256
    assert contract["cpuct"] == 2.0
    assert contract["fpu"] == -0.25
    assert contract["watchdog"] == 777


def test_permit_is_refreshed_for_each_attempt_after_legacy_ttl(monkeypatch) -> None:
    clock = iter((0.0, DEFAULT_PERMIT_TTL_SECONDS + 1.0))
    monkeypatch.setattr(execution_permit.time, "time", lambda: next(clock))
    with _production_authority(
        mode="test", topology="torus9", run_id="evaluation", code_identity="commit"
    ):
        with _child_execution_permit(
            action_type="arena",
            topology="torus9",
            run_id="evaluation",
            code_identity="commit",
            attempt=1,
        ) as first:
            first_payload = dict(first)
            assert first_payload["attempt"] == 1
        with _child_execution_permit(
            action_type="arena",
            topology="torus9",
            run_id="evaluation",
            code_identity="commit",
            attempt=2,
        ) as second:
            assert second["attempt"] == 2
            assert second["issued_at"] > first_payload["issued_at"]
            assert PERMIT_ENV in execution_permit.os.environ


def test_workflow_commits_selection_and_does_not_repeat_completed_steps(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_dict(
        {
            "workflow_id": "calibration-select-training",
            "topology": "torus9",
            "steps": [
                {
                    "step_id": "calibration",
                    "action": "calibration",
                    "config": {
                        "arms": [
                            {"komi": 0.5, "bias": 0.02},
                            {"komi": 1.5, "bias": 0.01},
                            {"komi": 2.5, "bias": 0.03},
                        ]
                    },
                },
                {
                    "step_id": "selection",
                    "action": "select",
                    "dependencies": ["calibration"],
                    "config": {
                        "source": {"$ref": "calibration.outputs.arms"},
                        "score": "bias",
                        "value": "komi",
                        "direction": "minimize",
                    },
                },
                {
                    "step_id": "training",
                    "action": "continuous_training",
                    "dependencies": ["selection"],
                    "config": {
                        "komi": {"$ref": "selection.outputs.selected"},
                    },
                },
            ],
        }
    )
    calls: list[object] = []

    def calibration(*, config, **_):
        return {"arms": config["arms"]}

    def training(*, config, **_):
        calls.append(config["komi"])
        return {"checkpoint": "reference-only"}

    first = WorkflowRunner(
        spec,
        root=tmp_path / "workflow",
        handlers={"calibration": calibration, "continuous_training": training},
    ).run()
    assert first["state"] == "COMPLETED"
    assert calls == [1.5]

    second = WorkflowRunner(
        spec,
        root=tmp_path / "workflow",
        handlers={"calibration": lambda **_: pytest.fail("completed step repeated"), "continuous_training": training},
    ).run()
    assert second["state"] == "COMPLETED"
    assert calls == [1.5]


def test_workflow_runs_ready_graph_until_complete_and_resolves_list_indexes(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_dict(
        {
            "workflow_id": "unordered-list-refs",
            "topology": "torus9",
            "steps": [
                {
                    "step_id": "training",
                    "action": "continuous_training",
                    "dependencies": ["selection"],
                    "config": {
                        "komi": {"$ref": "selection.outputs.selected"},
                        "selected_result": {"$ref": "calibration.outputs.1"},
                    },
                },
                {
                    "step_id": "selection",
                    "action": "select",
                    "dependencies": ["calibration"],
                    "config": {
                        "source": {"$ref": "calibration.outputs"},
                        "score": "metrics.bias",
                        "value": "komi",
                    },
                },
                {
                    "step_id": "calibration",
                    "action": "calibration",
                    "config": {},
                },
            ],
        }
    )
    seen: list[object] = []
    result = WorkflowRunner(
        spec,
        root=tmp_path / "unordered",
        handlers={
            "calibration": lambda **_: [
                {"komi": 1.5, "validity": "VALID", "metrics": {"bias": 0.2}},
                {"komi": 2.5, "validity": "VALID", "metrics": {"bias": 0.1}},
            ],
            "continuous_training": lambda *, config, **_: seen.append(config) or {"done": True},
        },
    ).run()

    assert result["state"] == "COMPLETED"
    assert seen == [
        {
            "komi": 2.5,
            "selected_result": {
                "komi": 2.5,
                "validity": "VALID",
                "metrics": {"bias": 0.1},
            },
        }
    ]


def test_workflow_stop_is_durable_and_blocks_later_steps(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_dict(
        {
            "workflow_id": "explicit-stop",
            "topology": "torus9",
            "steps": [
                {"step_id": "stop", "action": "stop", "config": {"reason": "operator"}},
                {"step_id": "later", "action": "calibration", "config": {}},
            ],
        }
    )
    calls: list[int] = []
    first = WorkflowRunner(
        spec,
        root=tmp_path / "stop",
        handlers={"calibration": lambda **_: calls.append(1)},
    ).run()
    second = WorkflowRunner(
        spec,
        root=tmp_path / "stop",
        handlers={"calibration": lambda **_: calls.append(2)},
    ).run()

    assert first["state"] == "STOPPED"
    assert second["state"] == "STOPPED"
    assert calls == []
    assert first["steps"]["later"]["status"] == "PENDING"


def test_workflow_durable_supervisor_stop_is_not_retried_or_continued(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_dict(
        {
            "workflow_id": "supervisor-stop",
            "topology": "torus9",
            "steps": [
                {
                    "step_id": "arena",
                    "action": "arena",
                    "failure_policy": {
                        "on_technical_failure": "retry",
                        "max_retries": 3,
                    },
                    "config": {},
                },
                {"step_id": "later", "action": "calibration", "dependencies": ["arena"]},
            ],
        }
    )
    attempts: list[int] = []

    def stopped(**_kwargs):
        attempts.append(1)
        raise RuntimeError("Arena has a durable supervisor stop: supervisor-stop.json")

    result = WorkflowRunner(
        spec,
        root=tmp_path / "supervisor-stop",
        handlers={"arena": stopped, "calibration": lambda **_: pytest.fail("must not continue")},
    ).run()

    assert result["state"] == "STOPPED"
    assert result["steps"]["arena"]["attempts"] == 1
    assert result["steps"]["later"]["status"] == "PENDING"
    assert attempts == [1]


def test_workflow_rejects_invalid_calibration_result_for_selection(tmp_path: Path) -> None:
    spec = WorkflowSpec.from_dict(
        {
            "workflow_id": "invalid-selection",
            "topology": "torus9",
            "steps": [
                {"step_id": "calibration", "action": "calibration", "config": {}},
                {
                    "step_id": "selection",
                    "action": "select",
                    "dependencies": ["calibration"],
                    "config": {
                        "source": {"$ref": "calibration.outputs"},
                        "score": "metrics.bias",
                        "value": "komi",
                    },
                },
            ],
        }
    )
    with pytest.raises(WorkflowError, match="validity"):
        WorkflowRunner(
            spec,
            root=tmp_path / "invalid",
            handlers={
                "calibration": lambda **_: [
                    {"komi": 1.5, "validity": "INVALID", "metrics": {"bias": 0.0}}
                ]
            },
        ).run()


def test_scalar_komi_cannot_override_validated_targets():
    with pytest.raises(ValueError, match="self_play.komi"):
        _continuous_config({"parent_checkpoint": {}, "lineage_id": "selected",
                            "effective_config": {}, "komi": 2.5, "arena_cadence": 1, "arena_config": {}})


def test_soft_stopped_training_resumes_before_dependent_steps(tmp_path):
    spec = WorkflowSpec.from_dict({
        "workflow_id": "pause-resume", "topology": "torus9",
        "steps": [
            {"step_id": "train", "action": "continuous_training", "config": {}},
            {"step_id": "evaluate", "action": "arena", "dependencies": ["train"], "config": {}},
        ],
    })
    attempts = []

    def train(*, resume, **kwargs):
        attempts.append(resume)
        return {"state": "COMPLETED" if resume else "SOFT_STOPPED"}

    def run():
        return WorkflowRunner(spec, root=tmp_path, handlers={
            "continuous_training": train, "arena": lambda **kwargs: {},
        }).run()

    paused = run()
    assert paused["state"] == "SOFT_STOPPED"
    assert paused["steps"]["evaluate"]["status"] == "PENDING"
    assert run()["state"] == "COMPLETED"
    assert run()["state"] == "COMPLETED"
    assert attempts == [False, True]


def test_two_workflow_ids_cannot_admit_same_lineage(tmp_path):
    def runner(name):
        return WorkflowRunner(WorkflowSpec.from_dict({
            "workflow_id": name, "topology": "torus9", "steps": [
                {"step_id": "train", "action": "continuous_training", "config": {"lineage_id": "shared"}}]
        }), root=tmp_path / name, handlers={"continuous_training": lambda **kw: {}})

    with runner("first")._exclusive_lock():
        with pytest.raises(WorkflowError, match="already managed"):
            runner("second").run()
    assert not (tmp_path / "second/state.json").exists()
    assert runner("second").run()["state"] == "COMPLETED"


@pytest.mark.parametrize("operation,expected", [("pause", "PAUSED"), ("stop", "SOFT_STOPPED")])
def test_control_survives_interrupted_boundary_write(tmp_path, monkeypatch, operation, expected):
    from gocube_golden.orchestrator_v2.operator_pause import workflow_control
    from gocube_golden.orchestrator_v2.operator_job import parse_job, SCHEMA
    from gocube_golden.process_supervision import atomic_write_json

    payload = {"schema": SCHEMA, "run_id": "mixed", "parent": "base/M1", "training": {"iterations": 1},
               "arenas": [{"id": "final", "candidate": "base/M1", "reference": "base/M0"}]}
    base = tmp_path / "torus9/orchestration"
    plan = base / "jobs/mixed"
    raw = {"workflow_id": "mixed", "topology": "torus9", "steps": [
        {"step_id": "train", "action": "continuous_training", "config": {"lineage_id": "mixed"}},
        {"step_id": "evaluate", "action": "arena", "dependencies": ["train"], "config": {}}]}
    atomic_write_json(plan / "parameters.json", parse_job(payload))
    atomic_write_json(plan / "resolved.json", {"workflow": raw})
    seen = []

    def train(**kwargs):
        seen.append("train")
        for _ in range(2):
            status = workflow_control(payload, tmp_path, operation, None)
            assert status["pending_operation"] == operation
        return {"state": "COMPLETED"}

    runner = WorkflowRunner(WorkflowSpec.from_dict(raw), root=base / "workflows/mixed",
                            handlers={"continuous_training": train, "arena": lambda **kw: seen.append("arena")})
    original = runner._persist

    def fault(state, **kwargs):
        if state["state"] == expected:
            raise OSError("lost before receipt")
        original(state, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(runner, "_persist", fault)
        with pytest.raises(OSError, match="lost before receipt"):
            runner.run()
    assert runner.run()["state"] == expected
    assert seen == ["train"]
    assert not workflow_control(payload, tmp_path, "status", None)["controller_active"]
    assert runner.run()["state"] == "COMPLETED"
    assert seen == ["train", "arena"]


def test_invalid_arena_cannot_commit_a_standalone_series(tmp_path):
    spec = WorkflowSpec.from_dict({"workflow_id": "series", "topology": "torus9", "steps": [
        {"step_id": "first", "action": "arena", "config": {}},
        {"step_id": "next", "action": "arena", "config": {}, "dependencies": ["first"]},
    ]})
    seen = []

    def invalid(step, **kwargs):
        seen.append(step.step_id)
        return {"validity": "TECHNICAL"}

    runner = WorkflowRunner(spec, root=tmp_path, handlers={"arena": invalid})
    assert runner.run()["state"] == runner.run()["state"] == "STOPPED"
    assert seen == ["first"]


def test_failed_training_result_blocks_completion(tmp_path):
    spec = WorkflowSpec.from_dict({"workflow_id": "unfinished", "topology": "torus9", "steps": [
        {"step_id": "train", "action": "continuous_training", "config": {}}
    ]})
    runner = WorkflowRunner(spec, root=tmp_path, handlers={"continuous_training": lambda **kw: {"state": "FAILED"}})
    with pytest.raises(WorkflowError, match="unfinished"):
        runner.run()
    assert json.loads(runner.state_path.read_text())["state"] == "FAILED"


def test_experiment_result_can_include_frozen_contract(tmp_path):
    from gocube_golden.artifact_graph import EffectiveConfig

    spec = WorkflowSpec.from_dict({"workflow_id": "frozen", "topology": "torus9", "steps": [
        {"step_id": "ab", "action": "experiment", "config": {}}
    ]})
    cfg = EffectiveConfig(topology="torus9", compatibility={"input_channels": 5}, training={"optimizer": "Adam"})
    runner = WorkflowRunner(spec, root=tmp_path, handlers={"experiment": lambda **kw: cfg})
    assert runner.run()["steps"]["ab"]["outputs"]["training"]["optimizer"] == "Adam"


def test_worker_holds_both_locks_after_controller_loss(tmp_path):
    import sys
    from gocube_golden.orchestrator_v2.operator_pause import workflow_busy
    from gocube_golden.orchestrator_v2.supervisor import SupervisorV2

    def runner(name):
        spec = WorkflowSpec.from_dict({"workflow_id": name, "topology": "torus9", "steps": [
            {"step_id": "train", "action": "continuous_training", "config": {"lineage_id": "shared"}}]})
        return WorkflowRunner(spec, root=tmp_path / "torus9/orchestration/workflows" / name)

    first, other = runner("first"), runner("second")
    root = tmp_path / "torus9/active/shared"
    beat = root / "runtime/beat"
    supervisor = SupervisorV2(root, execution_id="test", liveness_path=beat, progress_path=beat,
                              command=[sys.executable, "-c", "import time; time.sleep(15)"])
    with first._exclusive_lock():
        child, _ = supervisor._start(1)
    try:
        # Even loss of the publication between fork and active-child is safe.
        supervisor.active_child_path.unlink()
        assert workflow_busy(first.root)
        with pytest.raises(WorkflowError, match="already managed"):
            with other._exclusive_lock():
                pytest.fail("second writer admitted")
    finally:
        child.terminate()
        child.wait(timeout=5)
    with other._exclusive_lock():
        assert not workflow_busy(first.root)


def test_pinned_runtime_without_lock_protocol_is_refused(tmp_path):
    from types import SimpleNamespace
    from gocube_golden.orchestrator_v2.production_entrypoint import require_writer_runtime

    spec = WorkflowSpec.from_dict({"workflow_id": "old", "topology": "torus9", "steps": [
        {"step_id": "train", "action": "continuous_training", "config": {"lineage_id": "old"}}]})
    with pytest.raises(ValueError, match="pin unchanged"):
        require_writer_runtime(SimpleNamespace(path=tmp_path), spec)
    assert not list(tmp_path.iterdir())
