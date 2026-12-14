"""A bounded CUDA self-play audit with new game IDs and no optimizer updates."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
from functools import partial
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from ..process_supervision import atomic_write_json
from ..provenance import file_sha256, sha256_fingerprint
from .artifact_resolver import ArtifactResolver
from .contracts import EffectiveConfig
from .execution_permit import require_child_execution_permit
from .immutable_runtime import validate_runtime_head
from .operator_pause import workflow_busy
from .pause import DRAIN_SECONDS, GenerationPaused, PausePaths, Snapshot, watch_pause
from .supervisor import SupervisorPolicy, SupervisorV2
from .workflow import WorkflowSpec


SHARD_GAMES = 128
AUDIT_ID = "torus9-pause-audit"
STAGES = ("baseline", "ordinary", "interrupt", "resume")
AUDIT_ONLY_PATHS = frozenset({
    "docs/orchestrator-v2/ORCHESTRATOR_V2_LAUNCH_GUIDE.md",
    "gocube_golden/orchestrator_v2/operator_guide.py",
    "gocube_golden/orchestrator_v2/operator_pause_audit.py",
    "gocube_golden/orchestrator_v2/production_entrypoint.py",
    "tests/test_operator_rollover.py",
})


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require_free_gpu(*, settle_seconds=0):
    # Fail closed when NVIDIA cannot confirm that no compute clients are active.
    deadline = time.monotonic() + settle_seconds
    while True:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=10)
        if not result.stdout.strip():
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("CUDA pause audit requires a GPU with no active compute processes")
        time.sleep(1)


def _run_stage(*, output, stage, repo_root, generation, launch_worker):
    stage_root = output / stage
    stage_root.mkdir()
    heartbeat = stage_root / "heartbeat.json"
    command = [sys.executable, "-m", __name__, str(output), stage]

    supervisor = SupervisorV2(
        stage_root, execution_id=f"{AUDIT_ID}:{stage}", command=command, cwd=repo_root,
        launcher=partial(launch_worker, command), liveness_path=heartbeat, progress_path=heartbeat,
        policy=SupervisorPolicy(max_retries=0, liveness_timeout_seconds=180),
        wait_for_descendants=True,
    )
    result = supervisor.run_once()
    if not result.success:
        raise RuntimeError(f"CUDA audit {stage} failed: {result.reason}")
    _require_free_gpu(settle_seconds=10)
    report = _read(stage_root / "report.json")
    if report["generation"] != generation or report["stage"] != stage:
        raise ValueError("CUDA pause audit stage identity mismatch")
    if stage == "interrupt":
        report["pause_seconds_to_group_exit"] = time.time() - report["requested_at"]
        atomic_write_json(stage_root / "report.json", report, strict=True)
    return report


def _trajectory_digest(records):
    provenance = {"git_commit", "git_tree", "git_worktree_clean"}
    return sha256_fingerprint([{key: value for key, value in record.items() if key not in provenance}
                               for record in sorted(records, key=lambda game: game["game_id"])])


def _prior_throughput(source, request, repo_root):
    prior = _read(source / "request.json")
    if any(prior[key] != request[key] for key in ("checkpoint", "sha256", "generation", "config")):
        raise ValueError("previous CUDA measurement used a different checkpoint or configuration")
    previous_commit = prior["commit"]
    paths = subprocess.check_output(["git", "diff", "--name-only", previous_commit, request["commit"], "--"],
                                    cwd=repo_root, text=True).splitlines()
    if not set(paths) <= AUDIT_ONLY_PATHS:
        raise ValueError("previous CUDA measurement used a different execution implementation")
    stages = []
    for stage in ("baseline", "ordinary"):
        root = source / stage
        report = _read(root / "report.json")
        if report["stage"] != stage or report["generation"] != request["generation"]:
            raise ValueError("previous CUDA stage identity mismatch")
        with gzip.open(root / "shard.games.jsonl.gz", "rt", encoding="utf-8") as stream:
            report["trajectory_sha256"] = _trajectory_digest(json.loads(row) for row in stream)
        stages.append(report)
    return stages


def audit_registered_job(validated, *, runs_root, output, repo_root, commit, launch_worker, repeat_capture=None):
    from .execution_permit import require_job_entry
    require_job_entry()
    spec = WorkflowSpec.from_dict(validated["resolved"]["workflow"])
    if (spec.topology != "torus9" or len(spec.steps) != 1
            or spec.steps[0].action != "continuous_training"
            or spec.steps[0].config["lineage_id"] != spec.workflow_id):
        raise ValueError("CUDA pause audit requires a registered single-step Torus9 training job")
    runs_root, output = Path(runs_root).resolve(), Path(output).resolve()
    if output == runs_root or runs_root in output.parents:
        raise ValueError("CUDA pause audit output must be outside runs root")
    base = runs_root / spec.topology
    plan = base / "orchestration" / "jobs" / spec.workflow_id
    lineage = base / "active" / spec.workflow_id
    workflow = base / "orchestration" / "workflows" / spec.workflow_id
    config = EffectiveConfig.from_dict(spec.steps[0].config["effective_config"])
    if "board_mix" in config.self_play:
        raise ValueError("Single-board CUDA pause audit does not support board_mix")
    if config.execution["device"] != "cuda" or not config.self_play.get("tree_reuse"):
        raise ValueError("CUDA pause audit requires the registered CUDA tree-reuse configuration")
    with (plan / ".registration.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (_read(plan / "parameters.json") != validated["parameters"]
                or _read(plan / "resolved.json") != validated["resolved"]):
            raise ValueError("CUDA audit inputs differ from the registered job")
        state = _read(PausePaths(lineage).state)
        if (workflow_busy(workflow) or state["state"] not in {"SOFT_STOPPED", "PAUSED", "COMPLETED"}
                or (lineage / "runtime" / "active-child.json").exists()):
            raise ValueError("CUDA pause audit requires an inactive registered job")
        _require_free_gpu()
        checkpoint = ArtifactResolver(runs_root).checkpoint(state["current_checkpoint"])
        generation = checkpoint.generation + 1
        request = {
            "generation": generation, "checkpoint": str(checkpoint.path), "sha256": checkpoint.ref.sha256,
            "config": config.to_dict(), "commit": commit, "drain_window_elapsed": repeat_capture is not None,
        }
        prior = []
        if repeat_capture is not None:
            source = Path(repeat_capture).resolve()
            if source == runs_root or runs_root in source.parents:
                raise ValueError("previous CUDA measurement must be outside runs root")
            prior = _prior_throughput(source, request, repo_root)
            request["throughput_source"] = str(source)
        output.mkdir()
        atomic_write_json(output / "request.json", request, strict=True)
        stages = prior + [_run_stage(output=output, stage=stage, repo_root=repo_root, generation=generation,
                                     launch_worker=launch_worker) for stage in STAGES[len(prior):]]
        baseline, ordinary, paused, resumed = stages
        report = {
            "checkpoint": checkpoint.ref.to_dict(), "config_fingerprint": config.fingerprint,
            "games_per_arm": SHARD_GAMES, "stages": stages,
            "ordinary_rate_change_percent": 100 * (ordinary["games_per_sec"] / baseline["games_per_sec"] - 1),
            "trajectories_bitwise_equal_after_resume": ordinary["trajectory_sha256"] == resumed["trajectory_sha256"],
            "targets_bitwise_equal_after_resume": ordinary["target_sha256"] == resumed["target_sha256"],
            "snapshot_games": paused["saved_games"], "snapshot_bytes": paused["snapshot_bytes"],
            "drain_window_elapsed": request["drain_window_elapsed"],
        }
        atomic_write_json(output / "report.json", report, strict=True)
        return report


def _target_digest(path):
    import torch

    digest = hashlib.sha256()
    games = torch.load(path, map_location="cpu", weights_only=True)["games"]
    ids = [game["game_id"] for game in games]
    if len(ids) != len(set(ids)):
        raise ValueError("CUDA pause audit produced duplicate learner games")
    samples = 0
    for game in games:
        digest.update(game["game_id"].encode())
        samples += len(game["score"])
        for key in ("observation", "pi", "z", "ownership", "score", "legal", "visits"):
            tensor = game[key].contiguous().numpy()
            digest.update(f"{key}:{tensor.shape}:{tensor.dtype}".encode())
            digest.update(tensor.tobytes())
    return digest.hexdigest(), len(ids), samples


def _restore_evidence(saved):
    _context, completed, suspended = saved
    return ({key: sha256_fingerprint(game.to_dict()) for key, game in completed.items()},
            {key: (tuple(game.trace), tuple(game.positions)) for key, game in suspended.items()})


def _validate_restored(records, saved):
    completed, suspended = saved
    for key, digest in completed.items():
        if sha256_fingerprint(records[key].to_dict()) != digest:
            raise ValueError("CUDA resume changed a game already completed before the pause")
    for key, (trace, positions) in suspended.items():
        record = records[key]
        if (record.final_action_trace[:len(trace)] != trace
                or record.positions[:len(positions)] != positions):
            raise ValueError("CUDA resume changed the prefix of a suspended game")


def run_stage(output, stage):
    import torch
    from ..torus9_adaptation import _GameUnpickler, selfplay
    from ..torus9_five_channel_training import OrdinaryTrainer, TrainingHeartbeat, publish_selfplay_shard
    from ..torus9_pcr import resolve_search_mode

    require_child_execution_permit(__name__, action_type="generation")
    request = _read(output / "request.json")
    require_child_execution_permit(__name__, action_type="generation", topology="torus9",
                                   run_id=AUDIT_ID, code_identity=request["commit"])
    validate_runtime_head(Path.cwd(), request["commit"])
    stage_root = output / stage
    generation = request["generation"]
    path = Path(request["checkpoint"])
    if file_sha256(path) != request["sha256"]:
        raise ValueError("CUDA pause audit checkpoint changed")
    cfg = EffectiveConfig.from_dict(request["config"])
    referee = request["config"]["self_play"].get("referee")
    referee_options = {}
    if (referee or {}).get("id") == "golden-2":
        referee_options = {"referee": referee}
    elif referee is not None:
        from tools.arena_profiles.daoqi_referee import prepare_oracle
        oracle, actual = prepare_oracle(cfg.self_play["komi"])
        if any(actual.get(key) != value for key, value in referee.items()):
            raise ValueError("CUDA audit referee differs from the registered rules")
        referee_options = {"referee": referee, "daoqi_oracle": str(oracle)}
    caps = resolve_search_mode(cfg.self_play)
    torch.set_num_threads(1)
    paths = PausePaths(output / "interrupt" if stage in {"interrupt", "resume"} else stage_root)
    paths.signal_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = Snapshot(paths.snapshot(generation, "selfplay-0000"),
                        {"checkpoint": request["sha256"], "config": cfg.fingerprint, "games": SHARD_GAMES})
    heartbeat = TrainingHeartbeat(stage_root / "heartbeat.json", generation)
    heartbeat.start()
    results = {}
    progress_times = {}
    requested_at = None
    ready_rss_kib = None

    def progress(done, total):
        nonlocal requested_at, ready_rss_kib
        progress_times.setdefault(done, time.perf_counter())
        heartbeat.mark("selfplay", done, total)
        if stage == "interrupt" and done >= 16 and requested_at is None:
            ready_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            requested_at = time.time()
            age = DRAIN_SECONDS + 1 if request.get("drain_window_elapsed") else 0
            atomic_write_json(paths.request, {"id": AUDIT_ID, "requested_at": requested_at - age}, strict=True)

    ids = [f"{AUDIT_ID}-{index:04d}" for index in range(SHARD_GAMES)]
    try:
        trainer = OrdinaryTrainer(path, learning_rate=cfg.training["learning_rate"],
                                  gradient_clip=cfg.training["gradient_clip"], batch_size=cfg.training["batch_size"],
                                  seed=cfg.execution["training_master_seed"], device="cuda")
        saved = None
        with ExitStack() as stack:
            if stage == "resume":
                saved = _restore_evidence(snapshot.load(_GameUnpickler.load_snapshot))
                paths.consume_request()
            signal = None
            if stage != "baseline":
                stack.enter_context(watch_pause(paths))
                signal = stack.enter_context(paths.open_signal())
            try:
                batch = selfplay(trainer.model, checkpoint=path, run_id=AUDIT_ID, ids=ids,
                                 seed=cfg.execution["selfplay_master_seed"], device="cuda",
                                 workers=cfg.execution["workers"], simulations=cfg.self_play["mcts_simulations"],
                                 search_mode=cfg.self_play.get("search_mode", "fixed"),
                                 pcr=cfg.self_play.get("pcr"), tree_reuse=cfg.self_play["tree_reuse"],
                                 progress=progress, pause_signal=signal, snapshot_factory=lambda: snapshot,
                                 recovering=stage == "resume", **referee_options)
            except GenerationPaused as paused:
                if stage != "interrupt":
                    raise
                peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                _context, completed, suspended = snapshot.load(_GameUnpickler.load_snapshot)
                tree_count = sum(game._tree.root is not None and bool(game._tree.root.edges)
                                 for game in suspended.values())
                if len(completed) != paused.progress["completed_games"] or not tree_count:
                    raise ValueError("CUDA pause did not capture unfinished games with a search tree")
                digest = _read(snapshot.manifest)["sha256"].split(":")[1]
                payload = snapshot.directory / digest
                results.update(paused.progress, requested_at=requested_at, snapshot_bytes=payload.stat().st_size,
                               snapshots_with_tree=tree_count, rss_before_pause_kib=ready_rss_kib,
                               owner_peak_rss_kib=peak_rss_kib)
            else:
                if stage == "interrupt":
                    raise ValueError("CUDA audit finished without reaching the pause boundary")
                records = {record.game_id: record for record in batch.records}
                if len(batch.records) != len(ids) or set(records) != set(ids):
                    raise ValueError("CUDA audit lost or duplicated a self-play game")
                if saved is not None:
                    _validate_restored(records, saved)
                shard_path = stage_root / "shard.pt"
                commit_started = time.perf_counter()
                publish_selfplay_shard(shard_path, batch, trainer.model, cfg, caps,
                                       expected=snapshot.identity, generation=generation, offset=0,
                                       number=SHARD_GAMES, games_count=SHARD_GAMES, mark=heartbeat.mark)
                shard_seconds = time.perf_counter() - commit_started
                digest, learner_games, samples = _target_digest(shard_path)
                results.update(record_sha256=sha256_fingerprint([records[key].to_dict() for key in ids]),
                               trajectory_sha256=_trajectory_digest(record.to_dict() for record in batch.records),
                               target_sha256=digest, learner_games=learner_games, training_samples=samples,
                               durable_shard_seconds=shard_seconds)
                if stage in {"baseline", "ordinary"}:
                    results["games_per_sec"] = 48 / (progress_times[64] - progress_times[16])
        atomic_write_json(stage_root / "report.json", {**results, "generation": generation, "stage": stage}, strict=True)
    finally:
        heartbeat.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    run_stage(args.output.resolve(), args.stage)
