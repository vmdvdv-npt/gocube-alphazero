from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from gocube_golden.orchestrator_v2 import ArenaRunner
from gocube_golden.orchestrator_v2 import production_entrypoint


ROOT = Path(__file__).resolve().parents[1]


def _run_legacy_entrypoint(path: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, path, *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def _run_v2_entrypoint(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "gocube_golden.orchestrator_v2.production_entrypoint", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("module", [
    "tools/training_orchestrator", "tools/training_orchestrator_core", "tools/torus9_run_driver",
    "tools/torus9_staged_sims_driver", "tools/torus9_staged_sims_harness",
    "tools/torus9_staged_sims_harness_impl", "gocube_golden/orchestrator",
    "gocube_golden/production_orchestrator", "gocube_golden/scenarios/komi/runner",
])
def test_retired_runners_are_absent(module):
    assert not (ROOT / (module + ".py")).exists()
    assert not hasattr(production_entrypoint, "run_spec")


def test_operator_job_rejects_a_v1_runner_selector():
    from gocube_golden.orchestrator_v2.operator_job import parse_job

    with pytest.raises(ValueError, match="unknown fields: orchestrator"):
        parse_job({"schema": "gocube-operator-job-v1", "run_id": "fixture", "orchestrator": "v1"})


def test_direct_v2_arena_runner_requires_production_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AZ_ORCHESTRATOR_VERSION", raising=False)

    with pytest.raises(RuntimeError, match="requires .*production_entrypoint"):
        ArenaRunner().run(object())  # type: ignore[arg-type]


def test_standalone_arena_cli_requires_production_entrypoint() -> None:
    result = _run_legacy_entrypoint("tools/arena.py", "--candidate", "/tmp/missing.pt")

    assert result.returncode != 0
    assert "requires" in result.stderr
    assert "orchestrator_v2.production_entrypoint" in result.stderr


@pytest.mark.parametrize(
    "command",
    ["run", "dataset-only", "pause-audit", "resume", "synthetic-benchmark", "continuous", "performance-tuning", "experiment", "komi-calibration", "workflow", "b64-perf-audit", "d270-policy-target-pilot"],
)
def test_public_production_launch_commands_are_disabled(command: str) -> None:
    result = _run_v2_entrypoint(
        command,
        "/tmp/configuration-is-not-read.json",
    )

    assert result.returncode != 0
    assert "invalid choice" in result.stderr or "--controller" in result.stderr


def test_hidden_workflow_controller_requires_operator_job_permit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        production_entrypoint,
        "_workflow_spec_from_payload",
        lambda _payload: type("Spec", (), {"topology": "torus9", "workflow_id": "job"})(),
    )

    with pytest.raises(RuntimeError, match="execution permit"):
        production_entrypoint._require_operator_workflow_controller({})


@pytest.mark.parametrize("action", ["continuous", "experiment"])
def test_direct_action_cannot_mint_its_own_authority(tmp_path, action):
    with pytest.raises(RuntimeError, match="workflow controller"):
        getattr(production_entrypoint, f"run_{action}_from_config")({}, runs_root=tmp_path)
    assert not list(tmp_path.iterdir())



def test_removed_calibration_cannot_mint_authority():
    assert not hasattr(production_entrypoint, "run_calibration_from_config")
