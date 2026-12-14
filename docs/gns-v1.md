# GoCube Native Search v1

Build from a clean checkout using the project Python, PyTorch headers, C++17 and CMake 3.18 or later.

```bash
tools/daoqi/install.sh --source-only
python -m gocube_golden.gns_build
python -m pytest -q tests/test_gns.py
```

The module lives under ~/.cache/gocube/gns, keyed by build recipe, source and Python ABI. Immutable children use the same module. The operator checks loadability before registering a comparison. Build again when the native source, compiler environment or Python changes.

## Provenance and semantics

[Daoqi 38e31dd](https://github.com/gcao/KataGo/tree/38e31dd05177a3fc6668c006eca74a4c9e983811)
supplies Board, toroidal chain and capture updates, suicide checks, incremental post-move position hashes and supporting core code. CMake compiles those files unchanged. The upstream license and contributors are in native/gns. Keep the separate license in cpp/core/sha2.cpp with distributions. No upstream weights or neural runtime are used.

Selection adapts getExploreSelectionValue and getFpuValueForChildrenAssumeVisited in cpp/search/searchexplorehelpers.cpp. The parameters below come from SearchParams::forTestsV2 and inherited defaults, fixed before play. They provide a reproducible baseline for a unit-weight search.

* Exploration uses 0.9 + 0.4 log(1 + child visits / 500), numerator offset 0.01, utility standard deviation prior 0.40 with weight 2 and scale 0.85.
* FPU blends the node mean with its neural value by visited policy mass. Subtract 0.1 at the root or 0.2 elsewhere times the square root of visited mass.
* Each node retains an initial neural observation plus unit-weight returns, including the second moment. Values are relative to the mover and change sign at each edge. The actor uses maximum visits with row-major ties and PASS last. One simulation completes one new root edge backup. The initial root evaluation costs one additional row. Reused roots skip it and retain historical visits. Terminal hits use no rows.
* One cooperative lane owns a sparse tree per role. Each descent copies the root board and updates it in C++. Positional superko includes the full root history and the current path using 128-bit Zobrist hashes. PASS never appends a board. Exactly two passes trigger the profile's Golden or Golden-2 terminal evaluator. No automatic ending, pass pruning or Daoqi territory adjudication.
* At an expansion the Python adapter materializes a trusted Golden transition for the existing observation codec. The common FP32 broker supplies policy and side-to-move WDL. V5 selects direct WDL at 1.5 and score tails at alternative komi. Ownership and score utility bonuses, uncertainty weighting, graph transpositions, LCB, subtree bias and virtual loss are disabled. Independent games run in parallel through cooperative workers.
* Self-play applies the existing Dirichlet transform to the original root policy, samples with the configured temperature and retains full visits for targets. Pause snapshots at move boundaries include the native subtree. The public online opt-in requires Golden-2. A new job defaults to golden-python.

## Board sizes

GNS v1 supports 9×9, 13×13, 16×16 and 19×19 tori. For a 5CH scratch
lineage training only on 16×16, set `self_play.board_mix` to `{"16": 1}`
and `self_play.search_backend` to `daoqi-native-v1` with Golden-2.
Include the reason for opting into GNS in `override_reason`. Select
`board_size: 16` separately for each Arena match.

## Evaluation

Use the [operator guide](orchestrator-v2/ORCHESTRATOR_V2_LAUNCH_GUIDE.md). gns-v1-s114000.json fixes the ordered start pool by seed and content digest. The 100-game match uses its first 50 pairs and 96 lanes. All three use fresh trees, Golden graph area, 1.5 komi, and one S114000 for both roles. gns-v1-timing.json uses 8 paired starts per size at 16 simulations with reuse. Compare first moves within pairs for identical positions. Later moves measure game throughput and reuse on diverging trajectories.

The summary includes W/L/D by candidate color, score, Elo and the paired 95% Hoeffding bounds transformed to Elo. A null Elo endpoint denotes an unbounded endpoint. Technical games contribute only to work counters and invalidate the paired interval. Per-move times are lane wall seconds. Wait spans submission through scheduler resumption, including overlap with other games. Search includes rules, encoding and transport preparation. Divide work by the matching elapsed interval. Summed lane seconds are not process wall time. Hardware telemetry and broker batches are shared across roles.
