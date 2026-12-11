"""Measure completed searches and one-visit inference batches on an idle RTX 3060."""

import argparse
import asyncio
from itertools import cycle, islice
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.training_efficiency_monitor import gpu_sample

from .positions import inference_positions
from .qualify import (
    ANALYSIS_OPTIONS, EXTERNAL, analysis_query, engine_command, engine_identity,
    environment, metadata, write_results,
)

VISITS = (64, 400, 1000)
BATCH_CAPACITIES = (1, 4, 8, 16)
BATCH_REQUESTS = 256
# With the NN cache disabled, analysis evaluates the root twice: before
# search to estimate the score center and at the first visit.
ROWS_PER_ONE_VISIT_QUERY = 2


def check_gpu(smi, allowed_pid=None):
    clients = subprocess.check_output(
        [smi, "--id=0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=3,
    )
    foreign = {int(line) for line in clients.splitlines() if line.strip()} - {allowed_pid}
    if foreign:
        raise RuntimeError(f"GPU 0 already has compute clients: {sorted(foreign)}")
    sample = gpu_sample(smi)
    if sample["status"] != "ok":
        raise RuntimeError(f"Cannot read GPU metrics: {sample}")
    gpu = next((row for row in sample["gpus"] if row["index"] == 0), None)
    if gpu is None or gpu["memory.used"] is None:
        raise RuntimeError("GPU 0 did not report device memory")
    return gpu


async def watch_gpu(smi, process, samples):
    try:
        while process.returncode is None:
            sample = await asyncio.to_thread(check_gpu, smi, process.pid)
            samples.append(sample["memory.used"])
            await asyncio.sleep(0.15)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
        if process.returncode is None:
            process.kill()
        raise


async def submit(process, requests):
    expected = {request["id"]: request for request in requests}
    started = time.perf_counter()
    process.stdin.writelines((json.dumps(request) + "\n").encode() for request in requests)
    await process.stdin.drain()
    for _ in requests:
        line = await asyncio.wait_for(process.stdout.readline(), timeout=300)
        if not line:
            raise RuntimeError("Analysis process closed before completing all queries")
        result = json.loads(line)
        query = expected.pop(result.get("id"), None)
        if query is None or result.get("isDuringSearch") or "error" in result or "warning" in result:
            raise RuntimeError(f"Unexpected analysis response: {result}")
        if result["rootInfo"]["visits"] != query["maxVisits"]:
            raise RuntimeError(f"Search did not reach its exact visit budget: {result['id']}")
    return time.perf_counter() - started


async def measure(smi, log_dir, capacity, queue):
    baseline = await asyncio.to_thread(check_gpu, smi)
    settings = {**ANALYSIS_OPTIONS, "numAnalysisThreads": capacity, "nnMaxBatchSize": capacity}
    gpu_samples = []
    measurements = []
    with (log_dir / "stderr.txt").open("wb") as stderr:
        process = await asyncio.create_subprocess_exec(
            *engine_command("cuda", "analysis", log_dir, settings), env=environment("cuda"),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=stderr,
        )
        monitor = asyncio.create_task(watch_gpu(smi, process, gpu_samples))
        try:
            for requests in queue:
                measurements.append(await submit(process, requests))
            process.stdin.close()
            if await asyncio.wait_for(process.wait(), timeout=30):
                raise RuntimeError("Analysis process failed")
        except Exception as error:
            raise RuntimeError(f"Analysis failed: {(log_dir / 'stderr.txt').read_text()[-4000:]}") from error
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
            await monitor

    log = "\n".join(path.read_text() for path in sorted(log_dir.glob("*.log")))
    if "useFP16 = false" not in log or not gpu_samples:
        raise RuntimeError("Missing FP32 launch confirmation or GPU samples")
    rows, batches = (int(re.findall(f"NN {label}: (\\d+)", log)[-1]) for label in ("rows", "batches"))
    return measurements, {
        "nn_rows_including_warmup": rows, "nn_batches_including_warmup": batches,
        "gpu": baseline, "device_memory_baseline_mib": baseline["memory.used"],
        "device_memory_peak_sample_mib": max(gpu_samples),
        "device_memory_peak_above_baseline_mib": max(0, max(gpu_samples) - baseline["memory.used"]),
        "memory_samples": len(gpu_samples), "options": settings,
    }


async def benchmark(smi):
    positions = inference_positions()
    warmup = [analysis_query("warmup", positions["midgame"], 1)]
    searches = [analysis_query(f"{name}-{visits}", moves, visits)
                for visits in VISITS for name, moves in positions.items()]
    with TemporaryDirectory(prefix="bench-search-", dir=EXTERNAL) as output:
        times, search_metrics = await measure(smi, Path(output), 1, [warmup, *([q] for q in searches)])
    search = {
        "runs": [{"id": query["id"], "completed_visits": query["maxVisits"],
                  "seconds": duration, "visits_per_second": query["maxVisits"] / duration}
                 for query, duration in zip(searches, times[1:])],
        **search_metrics,
    }
    batches = {}
    for capacity in BATCH_CAPACITIES:
        requests = [analysis_query(f"{i}-{name}", moves, 1)
                    for i, (name, moves) in enumerate(islice(cycle(positions.items()), BATCH_REQUESTS))]
        with TemporaryDirectory(prefix=f"bench-batch-{capacity}-", dir=EXTERNAL) as output:
            (_, seconds), metrics = await measure(smi, Path(output), capacity, [warmup, requests])
        # The warmup is a single request, so its two dependent evaluations
        # go through the server in separate batches.
        rows = metrics["nn_rows_including_warmup"] - ROWS_PER_ONE_VISIT_QUERY
        count = metrics["nn_batches_including_warmup"] - ROWS_PER_ONE_VISIT_QUERY
        if rows != ROWS_PER_ONE_VISIT_QUERY * BATCH_REQUESTS or not 0 < count <= rows:
            raise RuntimeError(f"Unexpected batched inference counters: {rows} rows in {count} batches")
        batches[str(capacity)] = {"completed_requests": BATCH_REQUESTS, "nn_rows": rows, "nn_batches": count,
                                  "seconds": seconds, "rows_per_second": rows / seconds,
                                  "requests_per_second": BATCH_REQUESTS / seconds,
                                  "actual_mean_batch_size": rows / count, **metrics}
    return {"searches": search, "batch_inference": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-id", required=True)
    args = parser.parse_args()
    smi = shutil.which("nvidia-smi")
    if not smi:
        parser.error("nvidia-smi is required")
    try:
        check_gpu(smi)
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    result = {**metadata(), "cuda_engine": engine_identity("cuda"),
              "positions": inference_positions(), **asyncio.run(benchmark(smi))}
    path = write_results(args.evaluation_id, "performance.json", result)
    print(path)


if __name__ == "__main__":
    main()
