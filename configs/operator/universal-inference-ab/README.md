# Legion: Universal Inference A/B
Use the existing V2 entrypoint, actual Legion hardware, and a fresh isolated runs root for each arm and repeat. Keep run IDs unchanged: names participate in game/start identity. These presets generate exactly one 384-game frozen collection or one 192-game Arena. No training.

1. Baselines: from a clean pinned post-#328 worktree run `arena-base.json` and `selfplay-base.json`. Invoke the benchmark script by absolute path from the Universal worktree; it selects the executing revision from your current Git worktree. Use a different runs root for every invocation of a new arm.
2. First controlled pipeline A/B, at the Universal revision: repeat each baseline, then compare `arena-prefetch-cap64.json` and `selfplay-prefetch-128.json`, respectively. Only the CPU preparation flag changes within these pairs. Baseline-to-baseline is a separate comparison of shared infrastructure. Leave graph policy fixed. Arena records device timings in both arms; self-play uses the same legacy graph policy at 128 contexts.
3. To isolate H2D copy-stream overlap, compare the same prefetched arms to `arena-prefetch-h2d-cap64.json` and `selfplay-prefetch-h2d-128.json`; change only H2D staging. To isolate self-play CPU result delivery, use `selfplay-prefetch-delivery-128.json` against `selfplay-prefetch-128.json`. Synthetic parity is not throughput evidence.
4. If justified by throughput and thermals, compare Arena cap 64/96/128/192 with prefetch on, wait fixed at 1 ms. Compare cap96 graph off/on separately; record actual replays rather than assuming eligibility. In self-play compare 192 then 256 contexts, retaining GPU cap 64. Do not interpret self-play context scaling as a clean context-only result if the inherited Graph policy changes: run both at an explicitly identical Graph setting on Universal before making that claim. Compare caps and wait as later separate factors, not a grid.

```bash
u="$HOME/projects/worktrees/universal-inference-v2"
cd "$u" # or another clean worktree at the exact control revision
runner="$u/tools/run_universal_inference_ab.sh"
job="$u/configs/operator/universal-inference-ab/arena-base.json"
root="$HOME/projects/operator-jobs/universal-legion-arena-base-r1/runs"
"$runner" "$job" "$root" check
# Only after exclusive GPU handoff and comparable starting temperature:
"$runner" "$job" "$root" run
"$runner" "$job" "$root" status
```

The script uses unprivileged WSL mount namespaces (same underlying UID/GID), read-only bind mounts of the selected canonical lineage directories, and a distinct writable output root. The official resolver checks the manifest and SHA in those mounts; files are not copied, and mounts are private to the controller/descendants. The launcher checks for current CUDA consumers and concurrent Universal launcher invocations, but is not a global GPU lock: wait for the prior controller and all its workers to exit, and arrange exclusive use before every arm. Do not archive/move the input lineages during an arm. Save the native `--check` output and commit for each arm. Treat unsupported mounts as a blocker; do not fall back to weight copies.

Record temperature, power mode and any competing work. Observe the operator's 86 C limit; do not alter hardware policies. Repeat promising pairs in reverse order. Compare full wall time, valid games/hour, time until final game, tail idle, stage timing, cap histogram, exact Graph outcomes, RAM/VRAM and thermals. Compare Arena outputs by game ID using `tools/report_arena_cuda_graph_ab.py` where execution settings match; for pipeline flags, inspect as intentional factor and compare canonical ID/start/trajectory fields directly. For self-play compare metadata, stable IDs/seeds, move traces and game targets; technical or missing games must be visible. Identical W/L/D alone is insufficient. Do not infer speedup from preflight or synthetic timings.

Use `tools/report_universal_selfplay_ab.py <baseline-lineage-dir> <optimized-lineage-dir>` for exact replay/trajectory digests, seed/actor checks and timing metrics without loading more than one replay shard at a time. For Arena comparison use `tools/report_arena_cuda_graph_ab.py --vary prefetch_batches` or `--vary prefetch_h2d` only for the intended factor.

Separate from match-speed measurements, use `"$PY" -m tools.check_universal_inference_weights --runs-root "$HOME/projects/gocube-alphazero/runs"` after exclusive Legion GPU handoff. This probe reads registered S2688/S1536 weight SHA, tests true 64/96 graph against exact eager heads on synthetic inputs on 9×9 and transferred 16×16, and records revision-check CPU overhead. It creates no run, takes no training steps and proves no speedup. The CUDA unit suite covers 13×13/19×19 with synthetic weights.

## Entry-point audit

- Ordinary 5CH, PCR, variable komi, board/budget mixes and resume: signed V2 generation worker calls the ordinary driver, then the same adaptation self-play adapter, shared broker and owner. The existing scientific shard/replay manifests and pause snapshots remain authoritative.
- Native frozen self-play: signed collection worker calls the same adapter/owner. The collect-only journal keeps durable IDs. Daoqi external collection supplies its own adapter and remains a distinct *evaluation backend*, not a duplicate Torch forward pipeline.
- Arena, ordered Arena comparisons (`arenas[]`, including winner chaining), and production standalone Arena tooling: the signed Arena broker uses the shared scheduler and adapters' common owner. The old `arena_series` JSON entry is already retired by V2 and is not an alternate execution route.
- Legacy revisions remain usable only through their existing immutable pins. Current direct gameplay entry points retain execution permits. `baseline` is a diagnostic policy within the common engine, not permission to launch a legacy orchestrator.
