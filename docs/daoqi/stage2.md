# Daoqi stage 2 — Torus9 qualification

**Unmodified Daoqi fails the GoCube Arena rules contract.** The native scorer
returns B+79.5 in a position where GoCube returns B+76.5 at komi 1.5. The
strict Daoqi move checker and neural policy enforce positional superko, while
both public input protocols accept a supplied history containing the forbidden
recapture. An Arena integration would need GoCube to validate every move and
adjudicate the result. Daoqi's internal search still scores its terminal nodes
using Daoqi area rules, which is a separate compatibility issue.

## Source and isolated build

The build uses the [Daoqi KataGo revision](https://github.com/gcao/KataGo/tree/38e31dd05177a3fc6668c006eca74a4c9e983811).
The original binary and the single copy of `DAOQI-daoqi-s60820864-d11149172`
(b20c256, format 10) come from the
[Daoqi KaTrain distribution](https://github.com/daoqiclub/katrain_daoqi/tree/3b013237823001f595eca4d24e9857d93042618a).
The compressed model SHA-256 is
`cae4094428c02392875dba1275ef7884a3357f7a886bb87765eb68877877e549`.

On Ubuntu x86-64 with CMake, GCC/G++, zlib and libzip development headers,
`curl`, `dpkg-deb`, `tar` and `xz` available:

```sh
tools/daoqi/install-dependencies.sh cpu
tools/daoqi/build.sh eigen
tools/daoqi/install-dependencies.sh cuda
tools/daoqi/build.sh cuda
external/daoqi/deps/cuda/bin/cuobjdump --list-elf external/daoqi/build/cuda/katago
```

The scripts verify package hashes, extract dependencies to `external/daoqi/deps/`
and put build products under `external/daoqi/build/`. They use the host's WSL2
NVIDIA driver interface. The CUDA build uses CUDA Toolkit 12.9.1 (NVCC
12.9.86), cuBLAS 12.9.1.4 and cuDNN 8.9.7.29 for CUDA 12. It targets SM 86
in an exported copy of the pinned source because upstream CMake overrides
the architecture cache option with a legacy list. The changes to that copy
are confined to CMake. NVCC uses an extracted GCC 14.3 toolchain and
Ubuntu 24.04 glibc headers. This avoids a conflict with glibc 2.43's math
declarations on the test host. The executable links the system libc.
See the [CUDA compiler requirements](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-installation-guide-linux/index.html)
and [cuDNN 8.9.7 support matrix](https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/support-matrix/index.html).

On 2026-12-11, `cuobjdump` reported `katago.1.sm_86.cubin` in the CUDA
executable. The loader resolved cuBLAS and cuDNN from the isolated prefix.
Both CUDA probes logged the RTX 3060 Laptop GPU, compute capability 8.6,
and `useFP16=false`, `useNHWC=false`, on Windows driver 581.57.

## Inference and wire protocol

Run the probes using a Python environment that already has the GoCube
test dependencies. `--cuda` adds the CUDA backend with one inference
thread, batch size 1, FP16 disabled and `NVIDIA_TF32_OVERRIDE=0`.

```sh
python -m tools.daoqi.qualify --cuda --evaluation-id daoqi-stage2-inference
```

The GTP `kata-raw-nn 0` command fixes symmetry and reports policy, white
win/loss/no-result, white ownership, lead, score mean and score mean
squared. The five full, alternating histories cover an asymmetric seam
capture, corner suicide, a midgame with and without a trailing pass and a
historical superko. The probe checks all 81 policy points and pass against
Golden's legal mask. It also compares the indexed probabilities against
JSON Analysis at one visit, with `conservativePass=false` in both
configurations, and verifies the turn number on each interface. The
published GTP numbers are rounded to 6 decimals for policy and value,
7 for ownership and 3 for score.

Maximum absolute differences across the five positions at GTP's printed
precision:

| Head | Rebuilt Eigen vs shipped Eigen | CUDA vs each Eigen binary |
| --- | ---: | ---: |
| Policy, including pass | 0 | 0.000001 |
| Value | 0 | 0.000001 |
| Ownership | 0 | 0.0000012 |
| Lead and score mean | 0 | 0 |
| Mean squared score | 0 | 0.001 |

All three engines matched the Golden legal masks and the policy indices
on both interfaces. The shipped binary identifies itself as
`beb47204a74aa3d0dcc3aea831619a3a53a8b366-dirty`. Its exact source remains
unknown.

| Engine | Executable SHA-256 |
| --- | --- |
| Shipped Eigen | `5f2fb3d62505771dd2798941574fb75a6f563fff1ffb4c18e22e7ea29c3da0f2` |
| Rebuilt Eigen | `120d7abb62857d7d57d5049c5be2f6f685548330619c3eaa905ff6d48685624e` |
| Rebuilt CUDA | `3db816582164b46f1aacb8a7aa2a77a2f553d0799ce202bfdd631ed8da6703b2` |

The local artifact is
`runs/torus9/evaluations/daoqi-stage2-inference-20261211/results/inference.json`.
It includes the ordered inputs, raw outputs, protocol replies, build
identity, configuration, script hashes and model provenance.

## Rule differential at komi 1.5

```sh
tools/katago_reference/build_oracle.sh --daoqi
python -m pytest -q tests/test_daoqi_rules.py
```

The oracle uses the pinned Daoqi `Board` and `BoardHistory` with the
existing JSONL reference harness. The fixtures reuse the stage 1 corner
capture and the existing wrap-ko and pass-alive shapes. Eight seeded
synthetic games compare both sides' board, next player, full legal mask,
pass count and terminal flag at each ply. CI builds the rule oracle
without the model.

| Check | Observed result |
| --- | --- |
| Torus 9×9 and both wraps | Legal masks and board transitions match. The capture at A1 requires both seams. |
| Positional superko | After five captures in a triple ko, W at E2 would recreate an old board even though the immediate ko is elsewhere. The strict oracle and GoCube both forbid it. Both allow it with the same stones and a fresh history. |
| Suicide | Both refuse W at A9 surrounded via both seams. |
| Two passes and Benson | Both remain active before and after the first pass in an all-points-pass-alive fixture and finish on the second. The Daoqi GTP and Analysis paths use ordered history without the selfplay auto-ending call. |
| Exact graph-area score | The sparse fixtures agree. In the two-region witness, GoCube counts white B9 as a stone and empty A9 as neutral. Daoqi counts both points for Black. All three GTP engines report B+79.5 after two passes. GoCube scores B+76.5. |
| Full-history inputs | Policy marks E2 illegal when all preceding moves are sent. GTP `play` and JSON Analysis replay accept the supplied illegal last move in all three binaries. The underlying `isLegalTolerant` path admits historical superko violations and can also admit multi-stone suicide. |

The test uses 1.5 as requested. The current default Golden training profile
uses 0.5.

## Performance

The RTX 3060 had a production training compute client throughout the
qualification. The batch-1 correctness probe ran with over 4 GiB of
free device memory. The idle-only harness refused to start. Completed
search speed, batched inference throughput and peak VRAM are unmeasured.

On a GPU with no other compute clients, the harness runs one persistent
analysis process per setting. It excludes startup and one warm-up query.
It requires every search to reach exactly 64, 400 or 1000 visits. For
batched inference it submits 256 one-visit requests per setting, verifies
two NN rows per request with the cache disabled and reports rows per
second, requests per second and the observed mean batch size. This is
runtime throughput through the Analysis protocol, including host overhead. Headline VRAM is the sampled device peak and peak above idle
baseline. WSL2 does not report per-process VRAM on this host.

```sh
python -m tools.daoqi.benchmark --evaluation-id daoqi-stage2-performance
```

The harness refuses a GPU with a foreign compute client and stops its own
process if another client appears. An evaluation ID resolves through
`gocube_golden.run_storage` under `runs/torus9/evaluations/<evaluation-id>/`.
The JSON records original model reference, artifact hashes, script and
configuration hashes, and engine settings. Each invocation uses a fresh
evaluation ID.
