"""Compare raw Daoqi backends and the analysis protocol on isolated Torus9 histories."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from gocube_golden.provenance import file_sha256
from gocube_golden.rules import apply_action, legal_actions
from gocube_golden.run_storage import ensure_evaluation_layout, evaluation_dir
from gocube_golden.state import PASS, initial_state
from gocube_golden.topology import TORUS_9X9

from .positions import KOMI, RULES, SIZE, TRIPLE_KO_CAPTURES, colored, inference_positions, point, scoring_stones

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "external" / "daoqi"
UPSTREAM = "38e31dd05177a3fc6668c006eca74a4c9e983811"
DISTRIBUTION = "3b013237823001f595eca4d24e9857d93042618a"
DISTRIBUTION_ROOT = EXTERNAL / "katrain_daoqi" / "katrain"
MODEL = DISTRIBUTION_ROOT / "models" / "model.bin.gz"
MODEL_HASH = "sha256:cae4094428c02392875dba1275ef7884a3357f7a886bb87765eb68877877e549"
ENGINES = {
    "original-eigen": DISTRIBUTION_ROOT / "KataGo" / "katago_eigen",
    "built-eigen": EXTERNAL / "build" / "eigen" / "katago",
    "cuda": EXTERNAL / "build" / "cuda" / "katago",
}
COMMON_OPTIONS = {
    "maxBoardSizeForNNBuffer": SIZE, "requireMaxBoardSize": "true",
    "nnRandomize": "false", "nnCacheSizePowerOfTwo": -1,
    "nnMaxBatchSize": 1, "numNNServerThreadsPerModel": 1,
    "assumeMultipleStartingBlackMovesAreHandicap": "false",
    "rootSymmetryPruning": "false", "conservativePass": "false",
}
CUDA_OPTIONS = {"cudaUseFP16": "false", "cudaUseNHWC": "false", "cudaGpuToUse": 0}
GTP_OPTIONS = {"defaultBoardSize": SIZE, "numSearchThreads": 1, "ponderingEnabled": "false",
               "allowResignation": "false"}
ANALYSIS_OPTIONS = {"numAnalysisThreads": 1, "numSearchThreadsPerAnalysisThread": 1}
TOLERANCE = {"policy": 0.0001, "value": 0.0001, "ownership": 0.0002,
             "score": 0.003, "score_squared": 0.02}


def model_identity():
    if file_sha256(MODEL) != MODEL_HASH:
        raise ValueError(f"Unexpected model SHA-256 at {MODEL}")
    return {"name": "DAOQI-daoqi-s60820864-d11149172", "architecture": "b20c256",
            "path": str(MODEL.relative_to(ROOT)), "sha256": MODEL_HASH,
            "source": f"https://github.com/daoqiclub/katrain_daoqi/blob/{DISTRIBUTION}/katrain/models/model.bin.gz"}


def environment(backend):
    deps = EXTERNAL / "deps"
    libraries = [deps / "cpu/usr/lib/x86_64-linux-gnu"]
    if backend == "cuda":
        libraries.extend((deps / "cuda/lib", deps / "cudnn/lib", Path("/usr/lib/wsl/lib")))
    return {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(map(str, libraries)),
            "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "0" if backend == "cuda" else "",
            "NVIDIA_TF32_OVERRIDE": "0"}


def config(mode):
    return EXTERNAL / "KataGo" / "cpp" / "configs" / f"{mode}_example.cfg"


def engine_command(backend, mode, log_dir, options):
    return [str(ENGINES[backend]), mode, "-model", str(MODEL), "-config", str(config(mode)),
            "-override-config", ",".join(f"{key}={value}" for key, value in {
                **COMMON_OPTIONS, **(CUDA_OPTIONS if backend == "cuda" else {}),
                "logDir": log_dir, **options,
            }.items())]


def engine_identity(backend):
    result = subprocess.run([str(ENGINES[backend]), "version"], env=environment(backend),
                            capture_output=True, check=True, text=True, timeout=30)
    identity = {"path": str(ENGINES[backend].relative_to(ROOT)), "sha256": file_sha256(ENGINES[backend]),
                "version": result.stdout.strip(), "build_source": UPSTREAM if backend != "original-eigen" else None}
    if backend == "cuda":
        cubins = subprocess.check_output(
            [str(EXTERNAL / "deps/cuda/bin/cuobjdump"), "--list-elf", str(ENGINES[backend])], text=True, timeout=30,
        )
        if "sm_86.cubin" not in cubins:
            raise ValueError("CUDA executable has no native SM 86 image")
        identity["cuda_images"] = cubins.splitlines()
        identity["gpu_and_driver"] = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True, timeout=3,
        ).strip()
    return identity


def expected_mask(moves):
    state = initial_state(topology=TORUS_9X9, komi=KOMI)
    for move in moves:
        state = apply_action(state, PASS if move == "pass" else point(move)).after
    return {SIZE * SIZE if action == PASS else action for action in legal_actions(state)}


def parse_raw(body):
    lines = body.splitlines()
    policy_start = lines.index("policy")
    ownership_start = lines.index("whiteOwnership")
    fields = dict(line.split() for line in lines[:policy_start])
    if fields["symmetry"] != "0":
        raise ValueError("Unexpected neural net symmetry")
    policy = [float(token) for line in lines[policy_start + 1:ownership_start - 1] for token in line.split()]
    label, passed = lines[ownership_start - 1].split()
    if label != "policyPass":
        raise ValueError("Expected pass following the policy grid")
    policy.append(float(passed))
    ownership = [float(token) for line in lines[ownership_start + 1:] for token in line.split()]
    if len(policy) != SIZE**2 + 1 or len(ownership) != SIZE**2 or not math.isfinite(policy[-1]):
        raise ValueError("Unexpected raw NN output dimensions or pass")
    if any(math.isinf(value) or value < 0 for value in policy):
        raise ValueError("Invalid policy probability")
    value = [float(fields[key]) for key in ("whiteWin", "whiteLoss", "noResult")]
    score = [float(fields[key]) for key in ("whiteLead", "whiteScoreSelfplay")]
    squared = [float(fields["whiteScoreSelfplaySq"])]
    if not all(math.isfinite(number) for number in ownership + value + score + squared):
        raise ValueError("Non-finite NN head")
    if abs(sum(value) - 1) > 0.00001 or abs(sum(p for p in policy if math.isfinite(p)) - 1) > 0.0001:
        raise ValueError("Policy or value probabilities are not normalized")
    return {"policy": [None if math.isnan(p) else p for p in policy], "ownership": ownership,
            "value": value, "score": score, "score_squared": squared}


def probe_gtp(backend, positions, log_dir):
    setup = ["boardsize 9", "kata-set-rules " + json.dumps(RULES), f"komi {KOMI}"]
    commands = [*setup, "kata-get-rules", "get_komi"]
    for moves in positions.values():
        commands.extend(["clear_board", *(f"play {color} {move}" for color, move in colored(moves)),
                         "showboard", "kata-raw-nn 0"])
    ko_probe = len(commands)
    commands.append(f"play W {TRIPLE_KO_CAPTURES[-1]}")
    black, white = scoring_stones()
    commands.extend(["clear_board", "set_position " + " ".join([*(f"B {move}" for move in black), f"W {white}"]),
                     "play B pass", "play W pass", "final_score", "quit"])
    result = subprocess.run(engine_command(backend, "gtp", log_dir, GTP_OPTIONS),
                            input="".join(f"{i} {command}\n" for i, command in enumerate(commands)),
                            capture_output=True, text=True, timeout=180, env=environment(backend))
    if result.returncode:
        raise RuntimeError(f"{backend} GTP exited {result.returncode}: {result.stderr[-4000:]}")
    replies = {}
    accepted_ko_probe = None
    for reply in result.stdout.strip().split("\n\n"):
        match = re.fullmatch(r"([=?])(\d+)\s*(.*)", reply, flags=re.DOTALL)
        if not match:
            raise ValueError(f"{backend} malformed GTP reply: {reply[:200]}")
        status, index, body = match.groups()
        index = int(index)
        if index == ko_probe:
            accepted_ko_probe = status == "="
        elif status != "=" or index in replies:
            raise ValueError(f"{backend} rejected {commands[index]!r}: {body}")
        replies[index] = body
    if set(replies) != set(range(len(commands))):
        raise ValueError(f"{backend} missing GTP replies")
    if json.loads(replies[3]) != RULES or float(replies[4]) != KOMI:
        raise ValueError(f"{backend} wrong GTP rules or komi: {replies[3]}, {replies[4]}")
    outputs = {}
    index = 5
    for name, moves in positions.items():
        index += len(moves) + 1
        if not replies[index].startswith(f"MoveNum: {len(moves)} "):
            raise ValueError(f"{backend} lost history for {name}: {replies[index]}")
        output = parse_raw(replies[index + 1])
        actual_mask = {i for i, p in enumerate(output["policy"]) if p is not None}
        if actual_mask != expected_mask(moves):
            raise ValueError(f"{backend} policy legality or indexing mismatch at {name}: {actual_mask ^ expected_mask(moves)}")
        outputs[name] = output
        index += 2
    return {"raw_nn": outputs, "final_score_witness": replies[len(commands) - 2],
            "gtp_accepted_illegal_superko": accepted_ko_probe}


def analysis_query(name, moves, visits, **extras):
    return {"id": name, "moves": colored(moves), "boardXSize": SIZE, "boardYSize": SIZE,
            "rules": RULES, "komi": KOMI, "maxVisits": visits, **extras}


def probe_analysis(backend, positions, log_dir, raw):
    requests = [analysis_query(name, moves, 1, includePolicy=True) for name, moves in positions.items()]
    ko_probe = "illegal-superko-input"
    ko_moves = positions["historical-superko"] + TRIPLE_KO_CAPTURES[-1:]
    requests.append(analysis_query(ko_probe, ko_moves, 1))
    result = subprocess.run(engine_command(backend, "analysis", log_dir, ANALYSIS_OPTIONS),
                            input="".join(json.dumps(query) + "\n" for query in requests),
                            capture_output=True, text=True, timeout=180, env=environment(backend))
    if result.returncode:
        raise RuntimeError(f"{backend} analysis exited {result.returncode}: {result.stderr[-4000:]}")
    responses = {}
    for line in result.stdout.splitlines():
        reply = json.loads(line)
        name = reply["id"]
        if ("error" in reply and name != ko_probe) or name in responses or reply.get("isDuringSearch"):
            raise ValueError(f"{backend} invalid analysis reply: {reply}")
        responses[name] = reply
    ko_reply = responses.pop(ko_probe)
    if responses.keys() != positions.keys():
        raise ValueError(f"{backend} lost analysis queries")
    for name, moves in positions.items():
        reply = responses[name]
        policy = reply["policy"]
        if reply["turnNumber"] != len(moves) or reply["rootInfo"]["visits"] != 1:
            raise ValueError(f"{backend} did not analyze complete history for {name}")
        expected = raw[name]["policy"]
        if len(policy) != len(expected) or not all(map(math.isfinite, policy)):
            raise ValueError(f"{backend} invalid JSON policy at {name}")
        for i, (actual, target) in enumerate(zip(policy, expected)):
            if (actual < 0) != (target is None):
                raise ValueError(f"{backend} GTP and JSON legal masks differ at {name}, index {i}")
            if target is not None and abs(actual - target) > TOLERANCE["policy"]:
                raise ValueError(f"{backend} GTP and JSON probability differ at {name}, index {i}")
    accepted_ko_probe = "error" not in ko_reply and ko_reply.get("turnNumber") == len(ko_moves)
    return {"legal_queries": responses, "accepted_illegal_superko": accepted_ko_probe, "ko_probe_reply": ko_reply}


def compare_heads(reference, candidate):
    differences = {}
    for position, expected in reference.items():
        differences[position] = {}
        for head, baseline in expected.items():
            actual = candidate[position][head]
            if len(actual) != len(baseline) or any((a is None) != (b is None) for a, b in zip(actual, baseline)):
                raise ValueError(f"{position} {head} output shape or mask mismatch")
            deltas = [abs(a - b) for a, b in zip(actual, baseline) if a is not None]
            differences[position][head] = {"max_abs": max(deltas),
                                           "mean_abs": sum(deltas) / len(deltas)}
    return differences


def write_results(evaluation_id, filename, result):
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    path = evaluation_dir("torus9", evaluation_id)
    path.mkdir(parents=True, exist_ok=False)
    ensure_evaluation_layout(path)
    output = path / "results" / filename
    output.write_text(payload, encoding="utf-8")
    return output


def metadata():
    manifest = Path(__file__).with_name("dependencies.tsv")
    sources = ("positions.py", "qualify.py", "benchmark.py", "build.sh", "install.sh", "install-dependencies.sh")
    return {"created_at": datetime.now(timezone.utc).isoformat(),
            "repository_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "engine_source": f"https://github.com/gcao/KataGo/tree/{UPSTREAM}", "model": model_identity(),
            "config": {mode: {"path": str(config(mode).relative_to(ROOT)), "sha256": file_sha256(config(mode))}
                       for mode in ("gtp", "analysis")},
            "rules": {**RULES, "komi": KOMI}, "board": [SIZE, SIZE],
            "precision": {"engine_options": CUDA_OPTIONS, "NVIDIA_TF32_OVERRIDE": "0"},
            "common_options": COMMON_OPTIONS,
            "script_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in sources},
            "dependency_manifest_sha256": file_sha256(manifest),
            "dependency_manifest": manifest.read_text().splitlines()[1:],
            "cuda_build": {"toolkit": "12.9.1", "nvcc": "12.9.86", "cudnn": "8.9.7.29",
                           "target_architecture": "sm_86"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Also validate the CUDA build with batch size 1")
    parser.add_argument("--evaluation-id", help="Save full output under the canonical Torus9 evaluation directory")
    args = parser.parse_args()
    if args.evaluation_id and evaluation_dir("torus9", args.evaluation_id).exists():
        parser.error("Evaluation ID already exists")
    positions = inference_positions()
    result = {**metadata(), "positions": positions, "gtp_options": GTP_OPTIONS,
              "analysis_options": ANALYSIS_OPTIONS, "absolute_tolerances": TOLERANCE}
    probes = {}
    for backend in ENGINES if args.cuda else ("original-eigen", "built-eigen"):
        identity = engine_identity(backend)
        with TemporaryDirectory(prefix="probe-", dir=EXTERNAL) as log_dir:
            gtp = probe_gtp(backend, positions, log_dir)
            analysis = probe_analysis(backend, positions, log_dir, gtp["raw_nn"])
            logs = "\n".join(log.read_text() for log in sorted(Path(log_dir).glob("*.log")))
            if backend == "cuda" and "useFP16 = false" not in logs:
                raise ValueError("CUDA runtime did not report FP32")
        probes[backend] = {**identity, **gtp, "analysis": analysis, "engine_logs": logs}
    comparisons = [("original-eigen", "built-eigen")]
    if args.cuda:
        comparisons.extend((("built-eigen", "cuda"), ("original-eigen", "cuda")))
    differences = {f"{left} vs {right}": compare_heads(probes[left]["raw_nn"], probes[right]["raw_nn"])
                   for left, right in comparisons}
    passed = all(values["max_abs"] <= TOLERANCE[head]
                 for comparison in differences.values() for heads in comparison.values()
                 for head, values in heads.items())
    summary = {"differences": differences, "inference_passed": passed,
               "score_witness": {name: data["final_score_witness"] for name, data in probes.items()},
               "accepted_illegal_superko": {name: {"gtp": data["gtp_accepted_illegal_superko"],
                                                   "analysis": data["analysis"]["accepted_illegal_superko"]}
                                             for name, data in probes.items()}}
    if args.evaluation_id:
        path = write_results(args.evaluation_id, "inference.json", {**result, **summary, "engines": probes})
        summary["artifact"] = str(path)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
