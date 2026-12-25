"""Short synthetic matched FP32 network benchmark (not self-play throughput or training a lineage).

Run in an idle GPU window: python -m tools.benchmark_katago_nbt
"""
import argparse
import gc
import json
import statistics
import subprocess
import time

import torch

from gocube_golden.board_spec import BoardSpec
from gocube_golden.model_factory import new_model
from gocube_golden.torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID, MLV_ARCHITECTURE_ID


def temperature():
    value = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    )
    return int(value.strip())


def measure(arch, n, b, mode, repeats):
    if temperature() >= 83:
        raise RuntimeError("GPU too warm for an optional benchmark")
    torch.manual_seed(31)
    hidden, blocks = (192, 5) if arch == KATAGO_NBT_ARCHITECTURE_ID else (128, 16)
    model = new_model(hidden=hidden, blocks=blocks, architecture_id=arch, board=BoardSpec(n, n, 5.5)).cuda()
    x = torch.randn(b, 5, n*n, device="cuda")
    x[:, 2] = 1
    if mode == "training":
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, foreach=False)

        def fn():
            opt.zero_grad(set_to_none=True)
            loss = sum(t.square().mean() for t in model.forward_training(x))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()

    else:
        model.eval()

        @torch.inference_mode()
        def fn():
            return model(x)
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()

    if mode == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            capture = fn()
        # Replay must read the input, not just return stale captured outputs.
        x[:, 0].neg_()
        with torch.inference_mode():
            graph.replay()
            for actual, expected in zip(capture, fn()):
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
        fn = torch.inference_mode()(graph.replay)
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    elapsed = statistics.median(samples)
    return dict(ms=round(1000*elapsed, 2), positions_s=round(b/elapsed), samples=len(samples),
                allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20), temperature_C=temperature(),
                parameters=sum(p.numel() for p in model.parameters()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[9, 13, 16, 19])
    parser.add_argument("--train-batch", type=int, default=128)
    parser.add_argument("--inference-batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.85)
    print(json.dumps({"device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                      "cuda": torch.version.cuda, "precision": "float32/no-TF32"}), flush=True)
    for n in args.sizes:
        for mode, b in (("graph", args.inference_batch), ("training", args.train_batch)):
            for arch in (MLV_ARCHITECTURE_ID, KATAGO_NBT_ARCHITECTURE_ID):
                row = dict(architecture=arch, board=n, mode=mode, batch=b)
                try:
                    row.update(measure(arch, n, b, mode, args.repeats), status="ok")
                except torch.cuda.OutOfMemoryError:
                    row.update(status="OOM at 85% per-process VRAM cap")
                print(json.dumps(row), flush=True)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
