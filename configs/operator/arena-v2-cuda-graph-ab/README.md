# Legion: CUDA Graphs 64/96, Arena Torus9 V2

Six opt-in, **bounded** Arena-only plans. S2688 vs S1536; Torus9; komi 5.5; Golden-2 and GNS; 192 games, 96 paired starts with swapped colors; 16 workers × 12 active lanes; 64 MCTS simulations, no tree reuse, root noise off, wait 1 ms. Every plan enables the same device timing. The first A/B only changes `cuda_graphs` at cap 96. Then compare caps 64/96/192 while holding the graph setting fixed. Repeat in reversed order where possible.

The plans deliberately share the **same run ID, arena ID and seed**: the default startset is deterministic, and Arena derives game/search seeds from the pair and game IDs. Do not rename those IDs between arms. For each run (including repeats), use a new **independent** runs root with the same two registered checkpoint artifacts and sufficient space. Do not run concurrently or share a GPU with self-play/training. Check identical checkpoint SHA and start conditions, and begin from comparable temperatures and power settings.

Read the committed launch guide. For each arm use that arm's job file and runs root:

```sh
PY=/absolute/path/to/project/.venv/bin/python
V2=gocube_golden.orchestrator_v2.production_entrypoint
JOB=configs/operator/arena-v2-cuda-graph-ab/cap96-graph-off.json
"$PY" -m "$V2" job "$JOB" --runs-root "$ARM_ROOT" --check
"$PY" -m "$V2" job "$JOB" --runs-root "$ARM_ROOT"
```

Wait for controller exit before the next arm. Do not run production or unattended training. Verify every arm has a completed result and 192 valid, 0 technical games. Use `summary.json`, `games.jsonl` and `manifest.json` from that evaluation. Compare at least time to last game, overall/bulk/tail games per hour, peak VRAM and temperature, batch histogram and actual graph counts/statuses by model and row count. The following read-only helper verifies workload identity and counts gameplay divergences, excluding telemetry:

```sh
"$PY" tools/report_arena_cuda_graph_ab.py "$OFF_EVALUATION_DIR" "$ON_EVALUATION_DIR"
```

If graph replay count is zero, that arm cannot measure a graph speedup. If traces differ despite pinned starts, explicitly report the difference; the performance observations alone are not grounds to enable graphs.
