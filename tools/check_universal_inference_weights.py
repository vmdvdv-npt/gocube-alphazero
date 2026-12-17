"""Read-only real-weight GPU parity check; no games, training or performance claim."""
import argparse
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from gocube_golden._inference_graph import model_revision
from gocube_golden.artifact_resolver import ArtifactResolver
from gocube_golden.orchestrator_v2.operator_job import resolve_parent
from gocube_golden.orchestrator_v2.topology_binding import torus_profile
from tools.arena_inference import clear_arena_inference_owner_cache
from tools.arena_profiles import get_profile

REFERENCES = (
    "torus9-v5-s92000-mixed-heads-steps3000-20261216/S2688",
    "torus9-v5-s92000-mixed-lr3e4-20261216/S1536",
)


def check(runs_root):
    if subprocess.check_output(("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"),
                               text=True).strip():
        raise RuntimeError("GPU already has an active compute consumer")
    torch.set_num_threads(1)
    gpu = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Legion CUDA verification requires an exclusive NVIDIA CUDA device")
    resolver = ArtifactResolver(runs_root)
    rng = torch.Generator().manual_seed(2026121708)
    for selector in REFERENCES:
        node = resolve_parent(selector, resolver=resolver)
        for size in (9, 16):
            for komi in (1.5, 5.5):
                temperature = int(subprocess.check_output(("nvidia-smi", "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits"), text=True).splitlines()[0])
                if temperature >= 86:
                    raise RuntimeError("Operator temperature limit reached")
                profile_id = torus_profile(size=size, komi=komi, simulations=64, five_channel=True,
                                           referee="golden-2", reuse=False)
                eager, graph = get_profile(profile_id), get_profile(profile_id)
                graph.cuda_graphs = True
                graph.inference_device_timing = True
                model = graph.load_parent_model(graph.load_identity(node.path), gpu)
                revision_us = []
                for _ in range(30):
                    begin = time.perf_counter()
                    model_revision(model)
                    revision_us.append((time.perf_counter() - begin) * 1e6)
                checks = []
                with ThreadPoolExecutor(max_workers=1) as pack:
                    for rows in (64, 96):
                        # Synthetic positions exercise both color encodings
                        # against real immutable weights, not game strength.
                        stimuli = [torch.rand((rows, *graph.observation_shape), generator=rng) for _ in range(2)]
                        for i, cpu in enumerate(stimuli):
                            cpu[:, 2, :] = 1.0 if i == 1 else -1.0
                        baseline = [eager.infer_batch(model, x, gpu) for x in stimuli]
                        # Switching between eager/graph owners can evict old captures.
                        ahead = pack.submit(graph.prepare_inference, model, stimuli[0], gpu)
                        for i, expected in enumerate(baseline):
                            staged = ahead.result()
                            if i + 1 < len(stimuli):
                                ahead = pack.submit(graph.prepare_inference, model, stimuli[i + 1], gpu)
                            actual = graph.infer_batch(model, staged, gpu)
                            if not all(torch.equal(a, b) for a, b in zip(expected, actual)):
                                raise RuntimeError(f"Policy/WDL mismatch: {selector} {size} komi={komi} rows={rows}")
                        outcome = graph.last_infer_timing["cuda_graph_outcome"]
                        checks.append({"rows": rows, "equal": True, "last_graph_outcome": outcome})
                        if outcome != "replay":
                            raise RuntimeError(f"Graph replay unavailable for {selector} {size} komi={komi} rows={rows}: {outcome}")
                print(json.dumps(dict(checkpoint=selector, sha256=node.ref.sha256, board=size, komi=komi,
                                      gpu=torch.cuda.get_device_name(), temperature_before_c=temperature,
                                      revision_check_mean_us=statistics.mean(revision_us),
                                      checks=checks)), flush=True)
                clear_arena_inference_owner_cache()
                del model


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--runs-root", required=True, type=Path, help="canonical runs directory (read only)")
    check(arg.parse_args().runs_root)
