"""Versioned launch instructions and their reviewed interface contract."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import subprocess

GUIDE_PATH = "docs/orchestrator-v2/ORCHESTRATOR_V2_LAUNCH_GUIDE.md"
REPO_ROOT = Path(__file__).resolve().parents[2]
# Changes to these launch/mode interfaces require reviewing the guide and
# updating its contract marker. This is checked by CI and before job launch.
INTERFACE_PATHS = (
    "gocube_golden/orchestrator_v2/offline_profile.py",
    "gocube_golden/orchestrator_v2/offline_comparison.py",
    "gocube_golden/orchestrator_v2/training_graphs.py",
    "gocube_golden/orchestrator_v2/validation_batches.py",
    "gocube_golden/orchestrator_v2/contracts.py",
    "gocube_golden/orchestrator_v2/daoqi_collection.py",
    "gocube_golden/orchestrator_v2/replay_sources.py",
    "gocube_golden/run_lifecycle.py",
    "tools/arena_daoqi.py",
    "tools/daoqi/analysis-tree-reuse.patch",
    "tools/daoqi/analysis-tree-reuse-pcr.patch",
    "tools/daoqi/build-tree-reuse.py",
    "tools/arena_profiles/daoqi_report.py",
    "gocube_golden/orchestrator_v2/frozen_collection.py",
    "gocube_golden/orchestrator_v2/collection_queue.py",
    "gocube_golden/orchestrator_v2/stopped_replay.py",
    "gocube_golden/orchestrator_v2/_ordinary_replay_spool.py",
    "gocube_golden/orchestrator_v2/arena_child.py",
    "gocube_golden/orchestrator_v2/generation_child.py",
    "tools/arena_worker.py",
    "native/gns/CMakeLists.txt",
    "native/gns/search.cpp",
    "gocube_golden/gns.py",
    "gocube_golden/gns_build.py",
    "gocube_golden/orchestrator_v2/game_policy.py",
    "gocube_golden/arena_contract.py",
    "gocube_golden/search.py",
    "gocube_golden/orchestrator_v2/board_mix.py",
    "gocube_golden/orchestrator_v2/scratch_job.py",
    "gocube_golden/orchestrator_v2/adaptation.py",
    "gocube_golden/orchestrator_v2/topology_binding.py",
    "gocube_golden/orchestrator_v2/torus9_production.py",
    "gocube_golden/orchestrator_v2/scratch_run.py",
    "gocube_golden/orchestrator_v2/scratch_worker.py",
    "gocube_golden/orchestrator_v2/scratch_training.py",
    "gocube_golden/orchestrator_v2/scratch_thermal.py",
    "gocube_golden/orchestrator_v2/scratch_metrics.py",
    "gocube_golden/orchestrator_v2/scratch_data.py",
    "gocube_golden/orchestrator_v2/scratch_audit.py",
    "gocube_golden/orchestrator_v2/scratch_benchmark.py",
    "gocube_golden/torus9_m137_5ch.py",
    "gocube_golden/board_spec.py",
    "gocube_golden/model_factory.py",
    "gocube_golden/restnet.py",
    "gocube_golden/katago_nbt.py",
    "gocube_golden/multi_value.py",
    "gocube_golden/topology.py",
    "gocube_golden/torus9_monolith.py",
    "gocube_golden/torus9_new_komi_guard.py",
    "gocube_golden/torus9_rules.py",
    "gocube_golden/golden2.py",
    "gocube_golden/golden2_verify.py",
    "gocube_golden/golden2_daoqi.cpp",
    "tools/arena_profiles/__init__.py",
    "tools/arena_profiles/torus9.py",
    "tools/arena_engine.py",
    "tools/arena_inference.py",
    "gocube_golden/inference.py",
    "gocube_golden/_inference_graph.py",
    "gocube_golden/inference_queue.py",
    "gocube_golden/inference_metrics.py",
    "tools/arena_profiles/torus16.py",
    "tools/arena_profiles/torus_board.py",
    "gocube_golden/run_storage.py",
    "tools/arena_profiles/daoqi_referee.py",
    "tools/katago_reference/oracle.cpp",
    "gocube_golden/orchestrator_v2/replay_budget.py",
    "gocube_golden/orchestrator_v2/diagnostic_checkpoint.py",
    "gocube_golden/orchestrator_v2/learning_curve.py",
    "gocube_golden/orchestrator_v2/operator_guide.py",
    "gocube_golden/orchestrator_v2/operator_pause.py",
    "gocube_golden/orchestrator_v2/operator_pause_audit.py",
    "gocube_golden/orchestrator_v2/operator_recovery.py",
    "gocube_golden/orchestrator_v2/operator_rollover.py",
    "gocube_golden/orchestrator_v2/immutable_runtime.py",
    "gocube_golden/orchestrator_v2/supervisor.py",
    "gocube_golden/orchestrator_v2/pause.py",
    "selfplay_engine.py",
    "gocube_golden/selfplay_engine.py",
    "gocube_golden/torus9_adaptation.py",
    "gocube_golden/torus9_selfplay.py",
    "gocube_golden/orchestrator_v2/experiment_summary.py",
    "gocube_golden/orchestrator_v2/operator_job.py",
    "gocube_golden/orchestrator_v2/continuous_training.py",
    "gocube_golden/orchestrator_v2/_continuous_training_core.py",
    "gocube_golden/orchestrator_v2/production_entrypoint.py",
    "gocube_golden/orchestrator_v2/experiment_plan.py",
    "gocube_golden/orchestrator_v2/arena_runner.py",
    "gocube_golden/orchestrator_v2/_arena_runner_core.py",
    "gocube_golden/orchestrator_v2/production_generation.py",
    "gocube_golden/orchestrator_v2/replay_preparation.py",
    "gocube_golden/orchestrator_v2/operator_messages.py",
    "gocube_golden/notifications/__init__.py",
    "gocube_golden/notifications/dispatcher.py",
    "gocube_golden/notifications/formatter.py",
    "gocube_golden/notifications/events.py",
    "gocube_golden/notifications/store.py",
    "gocube_golden/process_supervision.py",
    "gocube_golden/orchestrator_v2/offline_replay.py",
    "gocube_golden/orchestrator_v2/execution_permit.py",
    "gocube_golden/orchestrator_v2/workflow.py",
    "gocube_golden/scenarios/experiment/runner.py",
    "gocube_golden/torus9_five_channel_training.py",
    "gocube_golden/torus9_pcr.py",
    "gocube_golden/policy_surprise.py",
)


def interface_fingerprint(root: Path = REPO_ROOT) -> str:
    digest = hashlib.sha256()
    for relative in INTERFACE_PATHS:
        digest.update(relative.encode() + b"\0")
        digest.update((root / relative).read_bytes() + b"\0")
    return digest.hexdigest()


def guide_metadata(root: Path = REPO_ROOT) -> dict[str, str]:
    path = root / GUIDE_PATH
    raw = path.read_bytes()
    marker = re.search(r"<!-- reviewed-interface-sha256: ([0-9a-f]{64}) -->", raw.decode())
    fingerprint = interface_fingerprint(root)
    if marker is None or marker.group(1) != fingerprint:
        raise ValueError(f"V2 launch guide is stale: review {path}, update its reviewed-interface-sha256 marker, and run the guide contract tests before launching.")
    identity = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True, check=False)
    identity = identity.stdout.strip() if identity.returncode == 0 else "main"
    return {"code_commit": identity, "path": str(path), "repository_path": GUIDE_PATH,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "reviewed_interface_sha256": fingerprint,
            "github": "https://github.com/vmdvdv-npt/gocube-alphazero/blob/" + identity + "/" + GUIDE_PATH}


def announce_guide() -> dict[str, str]:
    metadata = guide_metadata()
    print("Orchestrator V2: before selecting a mode or launching/resuming a job, "
          "read the launch guide for this code revision:\n" + metadata["path"] +
          "\nGitHub: " + metadata["github"], file=sys.stderr)
    return metadata


def read_guide() -> str:
    metadata = guide_metadata()
    return Path(metadata["path"]).read_text(encoding="utf-8")
