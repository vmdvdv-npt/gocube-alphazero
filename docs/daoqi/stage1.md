# Daoqi: first investigation (2026-12-10)

This is an investigation, not approval for an Arena comparison or teacher use.
The 9x9 rules and inference still need the differential checks listed below.

## Provenance and installation

Run `tools/daoqi/install.sh` from a checkout. It places the original files in
the ignored `external/daoqi/` directory and checks the compressed model hash.
There is one copy of the model, in the upstream distribution; do not copy it
to an evaluation directory.

* [Daoqi KaTrain distribution](https://github.com/daoqiclub/katrain_daoqi/tree/3b013237823001f595eca4d24e9857d93042618a): commit `3b013237823001f595eca4d24e9857d93042618a`, `katrain/models/model.bin.gz`, SHA-256 `cae4094428c02392875dba1275ef7884a3357f7a886bb87765eb68877877e549`.
* Model header: `DAOQI-daoqi-s60820864-d11149172`, model format 10, 22 spatial and 19 global inputs, 20 trunk blocks and 256 trunk channels. Thus the shipped weights are b20c256. The [authors' training report](https://daoqi.club/index.php?id=topic_ai_data_analysis) describes a 16x16-focused b20c256 run with over 260,000 self-play games; it does not independently identify the exact distributed checkpoint.
* [Daoqi KataGo branch](https://github.com/gcao/KataGo/tree/38e31dd05177a3fc6668c006eca74a4c9e983811): commit `38e31dd05177a3fc6668c006eca74a4c9e983811`. This is a source reference, not a verified source match for the binary.
* Distributed binaries report KataGo `v1.11.0`, revision `beb47204a74aa3d0dcc3aea831619a3a53a8b366-dirty`, compiled 2022-10-17. The dirty suffix means the binary's precise source cannot be established from that revision alone.

The supplied binaries need `libzip.so.4`. On this host only libzip5 was
installed. For this investigation the Ubuntu package `libzip4_1.7.3-1ubuntu2_amd64.deb`
was downloaded from `https://archive.ubuntu.com/ubuntu/pool/universe/libz/libzip/`
and extracted under `external/daoqi/runtime/root` with `dpkg-deb -x`, without
installing it system-wide. Package SHA-256:
`e129c629f11c1c6b6b8886a3562a56461e4972878c8d859a10cb8d05a08213e9`.
Use `LD_LIBRARY_PATH="$PWD/external/daoqi/runtime/root/usr/lib/x86_64-linux-gnu"`
when running the distributed executables on this host. The OpenCL binary also
requires an actual OpenCL implementation, not merely the loader.

## Observations and limits

* This Legion is WSL2, with an RTX 3060 and NVIDIA driver 581.57. OpenCL's
  `clGetPlatformIDs` returned -1001, zero platforms; the unmodified OpenCL
  executable aborted with `CL_PLATFORM_NOT_FOUND_KHR`. CUDA availability does
  not demonstrate OpenCL availability. A production training process was
  already using the GPU, so no additional GPU load was introduced.
* CPU diagnostic, Eigen, one search thread, batch size 1, empty 9x9 board,
  low process priority, concurrent training: the 64-visit request completed
  64 visits in 9.174 seconds including startup. With an 8-second search cap,
  requests for 400 and 1000 visits reached 77 and 72 visits in 10.107 and
  10.092 seconds including startup. The latter are capped, not completed-budget
  measurements; these timings are not representative GPU benchmarks.
* The supplied Eigen executable starts. GTP accepted `boardsize 9` and
  `boardsize 16`; analysis returned policy at both sizes. At exact 9x9 neural
  buffer size, the empty-board policy had 82 finite values and ownership 81
  finite values. At exact 16x16 the policy had 257 finite values and summed to
  approximately one. Both used a one-visit search. Policy ordering is rows
  from top left, with pass last, per upstream `docs/Analysis_Engine.md`.
  These are smoke tests, not numerical validation against another backend.
* GTP showed positional ko, area scoring, no suicide, no tax, no button and
  komi 1.5 after configuration. In a constructed position, surrounding white
  A1 with black J1, B1, A2 and A9 captured A1, exercising both wraps. The
  position was built using consecutive same-color GTP moves; the displayed
  move count reset, so it is not a test of full game history or superko.
* Source inspection shows toroidal adjacency and an optional Benson-based
  auto-ending path in self-play. This does not establish exact graph-area
  scoring equivalence, nor that every relevant playing/search path disables
  auto-ending. Nor does this establish correctness for liberties, connections,
  ko, replayed history and two-pass scoring over representative positions.
* The published Eigen backend describes zero-padded convolutions; a successful
  9x9 evaluation does not establish translational equivariance across torus
  boundaries or playing strength on a size trained with little or no emphasis.

To repeat the limited CPU smoke check after setting `LD_LIBRARY_PATH` as above:

```sh
OMP_NUM_THREADS=1 .venv/bin/python tools/daoqi/smoke.py \
  --engine external/daoqi/katrain_daoqi/katrain/KataGo/katago_eigen \
  --model external/daoqi/katrain_daoqi/katrain/models/model.bin.gz \
  --config external/daoqi/KataGo/cpp/configs/analysis_example.cfg --size 9
```

The script prints actual visits and wall time including process startup. It
does not measure move time alone or validate game rules.

The preferred prospective interface is KataGo's JSON analysis protocol: it
can supply explicit rules, complete ordered moves, board size, policy and
visits. Supply actual history rather than reconstructing a position with
`initialStones`; otherwise superko and history features are lost. Map policy
coordinates explicitly and independently validate legality and final scoring
with GoCube. GTP is useful for interactive play, but this investigation does not
authorize an adapter to claim full compatibility.

Before any strength comparison or teacher integration, establish an OpenCL
platform and verify its device and inference against CPU; run isolated
differential rule fixtures and full-history games against GoCube, including
seam captures, liberties, connections, superko, scoring and endings; check
policy indexing and finite outputs on nontrivial 9x9 positions; and benchmark
64, 400 and 1000 completed visits under controlled GPU load. Use the canonical
evaluation resolver for any evaluation artifacts.
