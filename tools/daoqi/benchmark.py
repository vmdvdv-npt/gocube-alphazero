"""Measure full searches and batched inference using the existing Daoqi CUDA build."""

import argparse
import asyncio
from itertools import cycle, islice
import json
import os
import platform
import re
import shutil
import subprocess
from statistics import mean, median
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from gocube_golden.run_storage import evaluation_dir
from tools.training_efficiency_monitor import gpu_sample

from .positions import COLUMNS, KOMI, RULES, colored, inference_positions
from .qualify import (
    ANALYSIS_OPTIONS, EXTERNAL, GTP_OPTIONS, TOLERANCE, analysis_query,
    compare_heads, engine_command, engine_identity, environment, metadata,
    parse_raw, write_results,
)

VISITS = (64, 400, 1000)
CAPACITIES = (1, 4, 8, 16, 32, 64)
BATCH_REQUESTS = 512
WARMUP_REQUESTS = 24
ROWS_PER_ONE_VISIT_QUERY = 2
MIN_FREE_MIB = 1024


def benchmark_positions():
    # Leave three rows open between two groups across the torus seam.
    late = tuple(move for i, column in enumerate(COLUMNS * 3)
                 for move in (f"{column}{i // 9 + 2}", f"{column}{i // 9 + 6}"))
    return {"opening": (), **inference_positions(), "late-54": late}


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
            timestamp = time.perf_counter()
            sample = await asyncio.to_thread(check_gpu, smi, process.pid)
            samples.append((timestamp, sample))
            await asyncio.sleep(0.1)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
        if process.returncode is None:
            process.kill()
            raise


def cpu_seconds(pid):
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK")


async def submit(process, requests):
    expected = {query["id"]: query for query in requests}
    process.stdin.writelines((json.dumps(query) + "\n").encode() for query in requests)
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
            raise RuntimeError(f"Search did not complete its exact visit budget: {result['id']}")
        if query["maxVisits"] > 1 and not result["moveInfos"]:
            raise RuntimeError(f"Missing move candidates: {result['id']}")


async def measure(smi, capacity, workers, precision, visits, positions):
    baseline = await asyncio.to_thread(check_gpu, smi)
    settings = {**ANALYSIS_OPTIONS, "numAnalysisThreads": workers, "nnMaxBatchSize": capacity,
                "cudaUseFP16": str(precision == "fp16").lower()}
    count = BATCH_REQUESTS if visits == 1 else len(positions) * max(4, (2 * workers + len(positions) - 1) // len(positions))
    requests = [analysis_query(f"{i}-{name}", moves, visits)
                for i, (name, moves) in enumerate(islice(cycle(positions.items()), count))]
    samples = []
    latencies = []
    with TemporaryDirectory(prefix="bench-", dir=EXTERNAL) as directory:
        log_dir = Path(directory)
        with (log_dir / "stderr.txt").open("wb") as stderr:
            process = await asyncio.create_subprocess_exec(
                *engine_command("cuda", "analysis", log_dir, settings), env=environment("cuda"),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=stderr,
            )
            monitor = asyncio.create_task(watch_gpu(smi, process, samples))
            try:
                for i in range(WARMUP_REQUESTS):
                    await submit(process, [analysis_query(f"warmup-{i}", positions["midgame"], 1)])
                start_cpu = cpu_seconds(process.pid)
                started = time.perf_counter()
                if workers == 1 and visits != 1:
                    for query in requests:
                        start = time.perf_counter()
                        await submit(process, [query])
                        latencies.append({"id": query["id"], "seconds": time.perf_counter() - start})
                else:
                    await submit(process, requests)
                ended = time.perf_counter()
                cpu = cpu_seconds(process.pid) - start_cpu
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
    if f"useFP16 = {settings['cudaUseFP16']}" not in log:
        raise RuntimeError(f"Missing confirmation of {precision}")
    warmup = WARMUP_REQUESTS * ROWS_PER_ONE_VISIT_QUERY
    rows, batches = (int(re.findall(rf"NN {label}: (\d+)", log)[-1]) - warmup
                     for label in ("rows", "batches"))
    if not 0 < batches <= rows <= batches * capacity or (visits == 1 and rows != 2 * count):
        raise RuntimeError(f"Unexpected NN counters: {rows} rows in {batches} batches")

    seconds = ended - started
    timed = [{"seconds_since_start": timestamp - started, **sample}
             for timestamp, sample in samples if started <= timestamp <= ended]
    if not timed:
        raise RuntimeError("No GPU samples in the measured interval")
    gpu = [sample["utilization.gpu"] for sample in timed if sample["utilization.gpu"] is not None]
    peak = max(sample["memory.used"] for sample in timed)
    durations = [entry["seconds"] for entry in latencies]
    return {
        "precision": precision, "capacity": capacity, "workers": workers, "visits": visits,
        "options": settings, "completed_searches": count, "seconds": seconds,
        "latencies": latencies, "mean_move_seconds": mean(durations) if durations else None,
        "median_move_seconds": median(durations) if durations else None,
        "searches_per_second": count / seconds, "visits_per_second": count * visits / seconds,
        "nn_rows": rows, "nn_batches": batches, "nn_evals_per_second": rows / seconds,
        "actual_mean_batch_size": rows / batches, "engine_cpu_percent_one_core": 100 * cpu / seconds,
        "gpu_utilization_percent": mean(gpu) if gpu else None, "gpu_baseline": baseline,
        "gpu_samples": timed, "device_memory_peak_mib": peak,
        "device_memory_peak_above_baseline_mib": max(0, peak - baseline["memory.used"]),
        "sampled_free_mib": baseline["memory.total"] - peak,
    }


def raw_heads(smi, precision, positions):
    check_gpu(smi)
    commands = ["boardsize 9", "kata-set-rules " + json.dumps(RULES), f"komi {KOMI}"]
    raw_ids = {}
    for name, moves in positions.items():
        commands.extend(["clear_board", *(f"play {color} {move}" for color, move in colored(moves))])
        raw_ids[len(commands)] = name
        commands.append("kata-raw-nn 0")
    commands.append("quit")
    options = {**GTP_OPTIONS, "cudaUseFP16": str(precision == "fp16").lower()}
    with TemporaryDirectory(prefix="bench-heads-", dir=EXTERNAL) as directory:
        result = subprocess.run(engine_command("cuda", "gtp", Path(directory), options),
                                input="".join(f"{i} {command}\n" for i, command in enumerate(commands)),
                                capture_output=True, text=True, check=True, timeout=180,
                                env=environment("cuda"))
        log = "\n".join(path.read_text() for path in Path(directory).glob("*.log"))
    if f"useFP16 = {options['cudaUseFP16']}" not in log:
        raise RuntimeError(f"Missing confirmation of {precision} for raw heads")
    outputs = {}
    for i, reply in enumerate(result.stdout.strip().split("\n\n")):
        match = re.fullmatch(r"=(\d+)\s*(.*)", reply, re.DOTALL)
        if not match or int(match[1]) != i:
            raise RuntimeError(f"GTP rejected command {i}: {reply}")
        if i in raw_ids:
            outputs[raw_ids[i]] = parse_raw(match[2])
    if outputs.keys() != positions.keys():
        raise RuntimeError("Missing raw NN heads")
    return outputs


async def benchmark(smi, positions):
    runs = []
    skipped = []

    async def run(precision, capacity, workers, visits, phase):
        print(f"{phase}: {precision}, capacity={capacity}, workers={workers}, visits={visits}", flush=True)
        result = await measure(smi, capacity, workers, precision, visits, positions)
        result["phase"] = phase
        runs.append(result)
        print(f"  {result['visits_per_second']:.1f} visits/s, {result['nn_evals_per_second']:.1f} NN/s,"
              f" {result['device_memory_peak_mib']:.0f} MiB", flush=True)
        return result

    for precision in ("fp32", "fp16"):
        inference = []
        for capacity in CAPACITIES:
            if capacity >= 32 and (inference[-1]["sampled_free_mib"] < MIN_FREE_MIB or
                                   inference[-1]["nn_evals_per_second"] <= inference[-2]["nn_evals_per_second"]):
                skipped.append({"precision": precision, "capacity_from": capacity,
                                "reason": "Previous inference step lacked throughput gain or free VRAM"})
                break
            inference.append(await run(precision, capacity, capacity, 1, "inference"))
        search = {}
        for result in inference:
            capacity = result["capacity"]
            search[capacity] = {}
            for visits in VISITS:
                search[capacity][visits] = await run(precision, capacity, capacity, visits, "search")
        peak = max(search, key=lambda cap: search[cap][400]["visits_per_second"])
        # Capacity 8 is the candidate for the shared-GPU operating point.
        for capacity in dict.fromkeys((1, 8, peak)):
            for visits in VISITS:
                await run(precision, capacity, capacity, visits, "repeat")

    heads = {precision: raw_heads(smi, precision, positions) for precision in ("fp32", "fp16")}
    differences = compare_heads(heads["fp32"], heads["fp16"])
    return {"runs": runs, "skipped": skipped, "raw_heads": heads, "head_differences": differences,
            "stage2_absolute_tolerances": TOLERANCE,
            "within_stage2_tolerances": all(metrics["max_abs"] <= TOLERANCE[head]
                                            for heads in differences.values()
                                            for head, metrics in heads.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-id", required=True)
    args = parser.parse_args()
    if evaluation_dir("torus9", args.evaluation_id).exists():
        parser.error("Evaluation ID already exists")
    smi = shutil.which("nvidia-smi")
    if not smi:
        parser.error("nvidia-smi is required")
    check_gpu(smi)
    positions = benchmark_positions()
    result = {**metadata(), "cuda_engine": engine_identity("cuda"), "positions": positions,
              "host": {"platform": platform.platform(), "python": platform.python_version(),
                       "logical_cpus": os.cpu_count()},
              "warmup_requests_per_process": WARMUP_REQUESTS,
              **asyncio.run(benchmark(smi, positions))}
    print(write_results(args.evaluation_id, "performance.json", result))


if __name__ == "__main__":
    main()
