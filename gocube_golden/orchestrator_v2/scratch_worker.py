"""Signed production generation child for the fixed historical window."""
from __future__ import annotations

from pathlib import Path

from ..artifact_resolver import ArtifactResolver
from ..notifications import create_telegram_dispatcher, flush_all
from ..process_supervision import read_json
from ..provenance import sha256_fingerprint
from ..torus9_five_channel_training import TrainingHeartbeat
from .execution_permit import require_child_execution_permit
from .immutable_runtime import validate_runtime_head
from .pause import PausePaths
from .scratch_data import immutable_json
from .scratch_training import train


def run_worker(request, result_path):
    plan = request["plan"]
    require_child_execution_permit("scratch", action_type="generation", topology="torus9",
                                   run_id=plan["lineage_id"], code_identity=request["commit"])
    validate_runtime_head(Path.cwd(), request["commit"])
    resolver = ArtifactResolver(request["runs_root"])
    root = resolver.runs_root / "torus9/active" / plan["lineage_id"]
    if read_json(root / "manifest.json")["config_fingerprint"] != sha256_fingerprint(plan):
        raise ValueError("unregistered scratch request")
    index = request["index"]
    result = root / f"runtime/results/scratch-{index}.json"
    if result_path.resolve() != result:
        raise ValueError("scratch result outside registered lineage")
    if result.exists():
        return
    beat = TrainingHeartbeat(root / "runtime/heartbeats/scratch.json", index)
    paths = PausePaths(root)
    beat.start()
    try:
        with paths.open_signal() as signal:
            def control():
                if signal[0]:
                    return "PAUSED"
                if (root / "control/soft-stop.json").exists():
                    return "STOPPED"
                return None

            outcome = train(plan, resolver, root, device="cuda", mark=beat.mark, control=control,
                            sink=create_telegram_dispatcher(root), completed_arena=request["completed_arena"])
        immutable_json(result, {"request_sha": sha256_fingerprint(request), "outcome": outcome})
    finally:
        beat.close()
        flush_all()
