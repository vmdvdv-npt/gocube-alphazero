"""Paired, bounded measurements within V2 offline-profile. No lineage writes."""
import hashlib
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import torch

from ..b64_speedup_comparison import load_reference, state_hash
from ..process_supervision import atomic_write_json
from ..torus9_five_channel_training import OrdinaryTrainer, OrdinaryReplayWindow
from .board_mix import BoardMix
from .replay_sources import quotas
from .scratch_training import step_rate
from .scratch_metrics import record_step

REFERENCE = "01b7e4a8e82aafc458b6fd722d3f3efa9c75eb1d"
DIGEST = "44667e9d4e312ebb8ecb60b43e3b5ed757f028923f7360607c23d1a13b51eab0"


def reference_source():
    path = "gocube_golden/torus9_five_channel_training.py"
    data = subprocess.check_output(["git", "show", f"{REFERENCE}:{path}"],
                                   cwd=Path(__file__).resolve().parents[2])
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected historical trainer source")
    return data


def timed_steps(trainer, plan, panels, heartbeat, *, window_class=None, warmup=10, progress=None):
    cfg = plan["offline_scratch"]
    budget = cfg["max_steps"]
    batches = BoardMix({}, quotas(plan["replay_sources"], budget)).schedule()
    metrics = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, warmup + 101):
        if step == warmup + 1:
            torch.cuda.synchronize()
            cache = getattr(trainer, "training_graphs", None)
            ready = len(cache.entries) if cache else 0
            start = time.perf_counter()
        trainer.learning_rate = step_rate(cfg["schedule"], step, budget, 0)
        for group in trainer.optimizer.param_groups:
            group["lr"] = trainer.learning_rate
        if progress is not None:
            begin = time.perf_counter()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        board, window, _, _ = panels[next(batches)]
        games = window.for_update(trainer.seed, step)
        if window_class is not None:
            # Both revisions must see their own immutable window type.
            games = window_class.from_games(games)
        metrics.append(trainer.step(games, board=board))
        if progress is not None:
            end_event.record()
            end_event.synchronize()
            record_step(progress, metrics[-1], time.perf_counter() - begin, torch.cuda.max_memory_allocated())
        heartbeat.mark("training", step, budget)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(seconds=seconds, warmup=warmup, ready=ready, peak_bytes=torch.cuda.max_memory_allocated(),
                metrics=state_hash(metrics), model=state_hash(trainer.model.state_dict()),
                adam=state_hash(trainer.optimizer.state_dict()),
                gradients=state_hash([p.grad for p in trainer.model.parameters()]),
                rng=state_hash((random.getstate(), torch.get_rng_state(), torch.cuda.get_rng_state())))


def check_pair(rows):
    for key in ("metrics", "model", "adam", "gradients", "rng"):
        if len({row[key] for row in rows}) != 1:
            raise RuntimeError(f"Offline comparison mismatch in {key}")


def history(plan, initial, panels, out, heartbeat, report):
    # Resolve a pinned trainer through the existing audit loader, never an
    # operator-selected Python file. The current model and permit stay shared.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "reference.py"
        path.write_bytes(reference_source())
        previous = load_reference(path, "sha256:" + DIGEST)
    old_window = sys.modules[previous.__module__].OrdinaryReplayWindow
    cfg = plan["offline_scratch"]
    seed = torch.load(initial, map_location="cpu", weights_only=True)["sampler"][0]
    report.update(reference=REFERENCE, seed=seed, passes=[])
    for klass, window in ((previous, old_window), (OrdinaryTrainer, OrdinaryReplayWindow)):
        random.seed(seed)
        torch.manual_seed(seed)
        trainer = klass(initial, device="cuda", learning_rate=step_rate(
            cfg["schedule"], 1, cfg["max_steps"], 0), seed=seed,
            gradient_clip=cfg["gradient_clip"], batch_size=cfg["batch_size"])
        row = timed_steps(trainer, plan, panels, heartbeat, window_class=window)
        report["passes"].append(row)
        atomic_write_json(out / "report.json", report)
        del trainer
    check_pair(report["passes"])


def graphs(plan, initial, panels, out, heartbeat, report):
    from .scratch_training import ScratchTrainer
    from .training_graphs import TrainingGraphs
    cfg = plan["offline_scratch"]
    report["passes"] = []
    for capture in (False, True):
        random.seed(cfg["training_seed"])
        torch.manual_seed(cfg["training_seed"])
        trainer = ScratchTrainer(cfg, "cuda", initial=initial)
        if capture:
            trainer.training_graphs = TrainingGraphs()
        start = time.perf_counter()
        row = timed_steps(trainer, plan, panels, heartbeat, warmup=32)
        row["total_s"] = time.perf_counter() - start
        if capture:
            cache = trainer.training_graphs
            row.update(graphs=len(cache.entries), replays=cache.replays, skips=cache.skips)
            del cache
        report["passes"].append(row)
        atomic_write_json(out / "report.json", report)
        del trainer
    check_pair(report["passes"])
    validation(plan, initial, panels, out, heartbeat, report)


def validation(plan, initial, panels, out, heartbeat, report):
    from .scratch_training import ScratchTrainer
    from .training_graphs import TrainingGraphs

    cfg = plan["offline_scratch"]
    trainer = ScratchTrainer(cfg, "cuda", initial=initial)
    report["validation"] = []
    for mode in ("eager", "slices", "capture", "replay", "slices", "eager"):
        if mode == "capture":
            trainer.training_graphs = TrainingGraphs()
        trainer.slice_validation = mode != "eager"
        if mode in ("eager", "slices"):
            trainer.training_graphs = None
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        scores = {name: trainer.score_split(val, "validation", heartbeat.mark, board=board)
                  for name, (board, _, val, _) in panels.items()}
        row = dict(seconds=time.perf_counter() - start, mode=mode, scores=state_hash(scores),
                   peak_bytes=torch.cuda.max_memory_allocated())
        if trainer.training_graphs is not None:
            row.update(replays=trainer.training_graphs.replays, skips=trainer.training_graphs.skips)
        report["validation"].append(row)
        atomic_write_json(out / "report.json", report)
        if row["scores"] != report["validation"][0]["scores"]:
            raise RuntimeError("Validation parity failed")


def paired(plan, initial, panels, out, heartbeat, report):
    """Clean end-to-end comparison with cold validation and the real save path."""
    import os
    from .scratch_training import Checkpoints, ScratchTrainer

    cfg = plan["offline_scratch"]
    report["passes"] = []
    for mode in ("eager", "auto"):
        root = out / mode
        (root / "runtime").mkdir(parents=True)
        (root / "checkpoints").mkdir()
        for name in ("dataset.json", "split.json"):
            os.link(out / name, root / name)
        atomic_write_json(root / "manifest.json", {"checkpoint_hashes": {}})
        store = Checkpoints(root, cfg, {"diagnostic": True})
        store.last = plan["initial"]
        random.seed(cfg["training_seed"])
        torch.manual_seed(cfg["training_seed"])
        trainer = ScratchTrainer(cfg, "cuda", initial=initial)
        if mode == "auto":
            trainer.enable_fast_paths(cfg, cfg["max_steps"])

        def score():
            start = time.perf_counter()
            scores = {name: trainer.score_split(val, "validation", heartbeat.mark, board=board)
                      for name, (board, _, val, _) in panels.items()}
            return time.perf_counter() - start, state_hash(scores)

        cold, before = score()
        progress = {}
        row = timed_steps(trainer, plan, panels, heartbeat, warmup=32, progress=progress)
        hot, after = score()
        start = time.perf_counter()
        store.save(trainer, progress)
        row.update(mode=mode, cold_s=cold, validation_s=hot, initial_scores=before,
                   scores=after, save_s=time.perf_counter() - start)
        raw = torch.load(root / store.last["path"], map_location="cpu", weights_only=True)
        for k in ("seconds", "peak"):
            raw["progress"]["interval"].pop(k)
        row["state"] = state_hash(raw)
        report["passes"].append(row)
        atomic_write_json(out / "report.json", report)
        del trainer
    check_pair(report["passes"])
    for key in ("initial_scores", "scores", "state"):
        if report["passes"][0][key] != report["passes"][1][key]:
            raise RuntimeError(f"Paired diagnostic mismatch in {key}")
