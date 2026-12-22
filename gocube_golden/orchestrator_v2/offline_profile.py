"""Bounded, non-publishing diagnostics on a completed uniform offline split."""
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch

from tools.training_efficiency_monitor import gpu_sample, process_sample
from ..b64_perf_audit import trace_summary
from ..process_supervision import read_json, atomic_write_json
from ..provenance import file_sha256
from ..torus9_five_channel_training import TrainingHeartbeat
from ..training_profile import Collector, span
from .board_mix import BoardMix
from .replay_sources import prepare_offline, quotas
from .scratch_metrics import record_step
from .scratch_training import ScratchTrainer, Checkpoints, step_rate


class PackedTransfer:
    """Experimental single async H2D. An event protects each pinned slot.

    Allocate a fresh device result per call because komi views can keep
    multiple batches alive until backward. Each field is byte-aligned for
    its original dtype, including int64 ownership and short final batches.
    """
    def __init__(self):
        self.slots = [None, None]
        self.cursor = 0

    def __call__(self, indices, device):
        with span("stack.packed"):
            fields = {}
            total = 0
            for key in ("observation", "pi", "z", "ownership", "score"):
                rows = [game[key][row] for game, row in indices]
                first = rows[0]
                if any(t.dtype != first.dtype or t.shape != first.shape for t in rows):
                    raise ValueError("Nonuniform packed replay tensors")
                nbytes = first.numel() * first.element_size() * len(rows)
                total = (total + 15) // 16 * 16
                fields[key] = (total, nbytes, rows)
                total += nbytes

            slot = self.slots[self.cursor]
            if slot is not None:
                slot[1].synchronize()
            if slot is None or slot[0].numel() < total:
                slot = (torch.empty(total, dtype=torch.uint8, pin_memory=True), torch.cuda.Event())
            host, ready = slot

            def views(storage):
                return {key: storage[offset:offset+n].view(rows[0].dtype).view(len(rows), *rows[0].shape)
                        for key, (offset, n, rows) in fields.items()}

            for key, target in views(host).items():
                torch.stack(fields[key][2], out=target)
        with span("h2d.packed"):
            result = host[:total].to(device, non_blocking=True)
            ready.record(torch.cuda.current_stream(device))
            self.slots[self.cursor] = slot
            self.cursor ^= 1
            return views(result)


def profile(payload, resolver, *, check):
    if set(payload) - {"mode", "run", "output"}:
        raise ValueError("Unknown offline profile parameter")
    mode = payload.get("mode", "auto")
    if mode not in ("auto", "baseline", "packed", "history", "graphs", "paired"):
        raise ValueError("Unknown diagnostic mode")
    root = Path(payload["run"]).resolve()
    out = Path(payload["output"]).resolve()
    runs = Path(resolver.runs_root).resolve()
    if (root.parent not in (runs / "torus9/active", runs / "torus9/archive")
            or out.exists() or out == runs or runs in out.parents):
        raise ValueError("Expected a registered run and a fresh output outside runs")
    if read_json(root / "runtime/state.json")["state"] != "COMPLETED":
        raise ValueError("Expected a completed run")
    request = root / "runtime/requests/scratch-0.json"
    plan = read_json(request)["plan"]
    cfg = plan["offline_scratch"]
    if (plan["lineage_id"] != root.name or plan.get("continuation") or "initial" not in plan
            or cfg["sampling"] != "uniform" or "linear_knots" not in cfg["schedule"]
            or "max_passes" in cfg or not plan.get("replay_sources")
            or cfg.get("parameter_mode") != "full_finetune" or cfg["max_steps"] < (132 if mode in ("graphs", "paired") else 112)):
        raise ValueError("Expected uniform fixed-step offline fine-tuning with linear schedule")
    manifest = read_json(root / "manifest.json")
    if (manifest["parent_checkpoint"] != plan["initial"]
            or read_json(root / "metadata/scratch-config.json")["training"] != cfg):
        raise ValueError("Offline request differs from registered training")
    initial = resolver.checkpoint(plan["initial"]).path
    identity = {"request": file_sha256(request), "parent": plan["initial"]["sha256"]}
    if mode == "history":
        from .offline_comparison import reference_source
        reference_source()
    if check:
        return identity
    out.mkdir(parents=True)
    (out / "runtime").mkdir()
    (out / "checkpoints").mkdir()
    atomic_write_json(out / "manifest.json", {"checkpoint_hashes": {}})
    heartbeat = TrainingHeartbeat(out / "runtime/heartbeat.json", 0)
    heartbeat.start()
    try:
        start = time.perf_counter()
        panels, dataset = prepare_offline(plan, resolver, out, heartbeat.mark, reuse=mode != "baseline")
        if dataset != {k: v for k, v in read_json(root / "dataset.json").items() if k != "sources"}:
            raise ValueError("Offline split drift")
        report = dict(identity, mode=mode, prepare_s=time.perf_counter() - start,
                      split=dataset["split_fingerprint"], dataset=dataset["dataset_fingerprint"])
        atomic_write_json(out / "report.json", report)
        from .offline_comparison import graphs, history, paired
        operation = {"history": history, "graphs": graphs, "paired": paired}.get(mode, measure)
        operation(plan, initial, panels, out, heartbeat, report)
        reader = next(iter(panels.values()))[1].games.reader
        report["mapped_shards"] = len(reader.store.mapped)
        report["mapped_bytes"] = sum(key[0].stat().st_size for key in reader.store.mapped)
        atomic_write_json(out / "report.json", report)
        return report
    finally:
        heartbeat.close()


def measure(plan, initial, panels, out, heartbeat, report):
    cfg = plan["offline_scratch"]
    random.seed(cfg["training_seed"])
    torch.manual_seed(cfg["training_seed"])
    trainer = ScratchTrainer(cfg, "cuda", initial=initial)
    if report["mode"] == "packed":
        trainer.diagnostic_transfer = PackedTransfer()
    budget = cfg["max_steps"]
    batches = BoardMix({}, quotas(plan["replay_sources"], budget)).schedule()
    progress = {}
    trajectory = []
    samples = []

    def update():
        step = trainer.update + 1
        lr = step_rate(cfg["schedule"], step, budget, 0)
        trainer.learning_rate = lr
        for group in trainer.optimizer.param_groups:
            group["lr"] = lr
        begin = time.perf_counter()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        with span("replay"):
            source = next(batches)
            board, window, _, _ = panels[source]
            games = window.for_update(trainer.seed, step)
        metrics = trainer.step(games, board=board)
        end.record()
        with span("step.sync"):
            end.synchronize()
        record_step(progress, metrics, time.perf_counter() - begin, torch.cuda.max_memory_allocated())
        heartbeat.mark("training", step, budget)
        trajectory.append((source, metrics))

    for _ in range(10):
        update()
    torch.cuda.reset_peak_memory_stats()
    collector = Collector(cuda=True, capture_positions=True)
    start = time.perf_counter()
    cpu = time.process_time()
    monitor_seconds = 0.
    with collector.activate():
        for i in range(100):
            update()
            if i % 10 == 0:
                before = time.perf_counter()
                samples.append([process_sample(os.getpid()), gpu_sample("nvidia-smi")])
                monitor_seconds += time.perf_counter() - before
    report.update(monitor_seconds=monitor_seconds, seconds=time.perf_counter() - start, cpu_s=time.process_time() - cpu,
                  peak=torch.cuda.max_memory_allocated(), samples=samples, spans=collector.finish(),
                  trajectory=list(trajectory), positions=hashlib.sha256(json.dumps(collector.positions).encode()).hexdigest())
    atomic_write_json(out / "report.json", report)
    start = time.perf_counter()
    report["scores"] = {name: trainer.score_split(val, "validation", heartbeat.mark, board=board)
                        for name, (board, _, val, _) in panels.items()}
    report["validation_s"] = time.perf_counter() - start
    weights = {source["id"]: source["weight"] for source in plan["replay_sources"]["datasets"]}
    report["means"] = {
        key: sum(weights[name] * row[key] for name, row in report["scores"].items()) / sum(weights.values())
        for key in next(iter(report["scores"].values()))}
    store = Checkpoints(out, cfg, {"diagnostic": True})
    store.last = plan["initial"]
    start = time.perf_counter()
    store.save(trainer, progress)
    report["save_s"] = time.perf_counter() - start
    report["checkpoint"] = store.last
    report["gradient"] = hashlib.sha256(b"".join(
        p.grad.detach().cpu().numpy().tobytes() for p in trainer.model.parameters()
        if p.grad is not None)).hexdigest()
    atomic_write_json(out / "report.json", report)
    if report["mode"] == "auto":
        report["validation_sweep"] = {}
        for size in (256, 512, 1024):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                scores = {name: trainer.score_split(val, "validation", heartbeat.mark,
                                                    board=board, validation_batch_size=size)
                          for name, (board, _, val, _) in panels.items()}
            except torch.cuda.OutOfMemoryError:
                report["validation_sweep"][str(size)] = {"oom": True}
                break
            report["validation_sweep"][str(size)] = dict(
                seconds=time.perf_counter() - start, peak=torch.cuda.max_memory_allocated(), scores=scores)
            atomic_write_json(out / "report.json", report)
    with torch.profiler.profile() as trace:
        start = time.perf_counter()
        update()
        update()
        elapsed = time.perf_counter() - start
    path = out / "trace.json"
    trace.export_chrome_trace(str(path))
    # Historical trace_summary groups async memcpy with synchronizations.
    # Keep the actual runtime calls separate for synchronization accounting.
    report["trace"] = trace_summary(path, 2, elapsed * 1000)
    report["calls"] = {e.key: e.count / 2 for e in trace.key_averages()
                       if e.key.startswith("cuda")}
    atomic_write_json(out / "report.json", report)
