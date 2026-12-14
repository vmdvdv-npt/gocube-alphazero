"""Bounded synthetic Torus9 performance diagnostic. Never opens replay."""
import gc
import time

import torch

from ..board_spec import TORUS9
from ..torus9_adaptation import validate_game
from ..torus9_five_channel_training import OrdinaryReplayWindow
from .operator_job import parse_job
from .scratch_training import ScratchTrainer


def synthetic_window():
    rng = torch.Generator().manual_seed(42)
    n, points = 1024, TORUS9.point_count
    stones = torch.randint(3, (n, points), generator=rng)
    legal = torch.cat((stones == 0, torch.ones(n, 1, dtype=torch.bool)), 1)
    side = (torch.arange(n) % 2 * 2 - 1).view(n, 1).expand_as(stones)
    obs = torch.stack((stones == 1, stones == 2, side, torch.zeros_like(side), stones == 0), 1)
    visits = torch.randint(1, 20, legal.shape, generator=rng) * legal
    color = side[:, 0]
    game = {"contract": TORUS9.target_fingerprint(), "observation": obs.float(),
            "pi": visits / visits.sum(1, keepdim=True), "visits": visits, "legal": legal,
            "ownership": torch.full_like(stones, 2), "score": -color * TORUS9.komi / TORUS9.score_scale,
            "z": torch.stack((color < 0, color == 0, color > 0), 1).float()}
    validate_game(game)
    return OrdinaryReplayWindow.from_games([game])


def elapsed_per_call(call, count):
    for _ in range(10):
        call()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / count


def measure(cfg, window):
    torch.cuda.reset_peak_memory_stats()
    trainer = ScratchTrainer(cfg, "cuda")
    batch = trainer.batch_size
    step = elapsed_per_call(lambda: trainer.step(window), 100)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    trainer.model.eval()
    with torch.inference_mode():
        inputs = window[0]["observation"][:batch].cuda()
        inference = elapsed_per_call(lambda: trainer.model(inputs), 200)
    return {"parameters": sum(p.numel() for p in trainer.model.parameters()),
            "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
            "update_ms": step * 1000, "positions_per_second": batch / step,
            "inference_positions_per_second": batch / inference, "hours_100k": step * 100000 / 3600}


def benchmark(payload):
    from .execution_permit import require_job_entry
    require_job_entry()
    cfg = parse_job(payload).get("offline_scratch")
    if not cfg or not torch.cuda.is_available():
        raise ValueError("synthetic-benchmark requires offline_scratch and CUDA")
    window = synthetic_window()
    rows = []
    cases = ((8, 80, 128), (8, 128, 128), (12, 128, 64),
             (12, 128, 128), (16, 128, 128), (12, 128, 256))
    for blocks, hidden, batch in cases:
        gc.collect()
        torch.cuda.empty_cache()
        row = {"blocks": blocks, "hidden": hidden, "batch_size": batch}
        try:
            row.update(measure({**cfg, **row}, window))
        except torch.cuda.OutOfMemoryError:
            row["error"] = "CUDA out of memory"
        rows.append(row)
    return {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "results": rows}
