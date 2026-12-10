# Torus9 training history

Open [the interactive HTML report](report.html) locally. GitHub stores the HTML as a file. Download it or open the checkout’s copy in a browser. [The metadata catalog](catalog.json) is the portable GoCube input. The [external benchmark inputs](external/README.md) add published Go 9×9 curves. See the [research report in Russian](external/ANALYSIS_RU.md) for the comparison.

## Update

From the project checkout that contains the existing `runs` tree, run:

```bash
.venv/bin/python -m gocube_history update
```

The command reads the existing active and archived lineage manifests, registered checkpoints, resolved configuration, completion records, replay ledgers, telemetry, and Arena summaries. It also reads known legacy layouts, the repository’s preserved Arena reports, and the supervisor’s durable Arena results. When an Arena report still exists in a pinned execution checkout, the supervisor’s recorded locator lets the command pick up its manifest and color-swapped outcomes automatically. Pinned historical profiles can be read from the local Git object database. The catalog retains evidence from prior updates when the original files are unavailable.

Use `--runs /path/to/runs` from a separate analytics worktree. Use `--evaluations /path/to/another/evaluations` for an existing external Arena directory. This option is repeatable. Use `--lineage` and `--reference LINEAGE/CHECKPOINT` to select the report’s model and recent comparator after a rollover.

Recover into a fresh catalog and HTML file:

```bash
.venv/bin/python -m gocube_history rebuild \
  --catalog /tmp/torus9-catalog.json --output /tmp/torus9-history.html
```

Recompute ratings and regenerate only the HTML from the saved catalog:

```bash
.venv/bin/python -m gocube_history report
```

The report command uses NumPy from the project environment. It needs only the catalog and report templates. The resulting HTML embeds the data and rendering code and opens without a network connection. The catalog and HTML can be written outside the repository with `--catalog` and `--output`. Repeating an update with the same evidence leaves both outputs byte-identical.

## Evidence and compute

- The catalog keys a checkpoint by lineage ID, checkpoint ID, and artifact SHA-256. Canonical paths come from the repository storage resolver and graph locator. The collector checks registered metadata hashes where available. It reads the saved checkpoint SHA from metadata and manifests. Checkpoint weights and replay tensors are outside the read path.
- The record retains the original model parent and a separate accounting parent when optimizer work is split at a verified prefix snapshot. A promoted snapshot with the same SHA and fresh workload contributes one copy of that work. The M137 5CH conversion preserves the documented model source. [M137 inference parity](../TORUS9_M137_5CH_PARITY_20260925.md)
- Each compute observation has a value, evidence location, and measurement class. A missing observation is absent. Counts from telemetry and explicitly documented zero-work steps are exact. Calculated simulations use observed moves times the recorded fixed search budget, or the sum of observed PCR cheap and full moves times their respective assigned budgets. A PCR estimate requires the two move counts to account for all observed moves. Nominal PCR probability is a configuration field. It is available for inspection beside the realized mix.
- The selected model’s compute covers its weight ancestry and additional identified fresh workloads that provided replay. A complete imported workload contributes once. When surviving generation-level telemetry cannot isolate a partial external replay import or overlapping shard set, the unallocated portion is marked missing. Offline training adds optimizer work and sampled positions without additional self-play. Reanalysis has its own counter when recorded.
- The project figures count cataloged self-play across all branches, with Arena and reanalysis reported separately. They include identifiable discarded experiments and technical Arena expenditure where counters survived. Experiments that left no discoverable metadata, discarded attempts whose costs cannot be isolated, and older or absent counters limit project coverage. Time is summed recorded phase wall time. It is independent of the number of GPUs and does not measure GPU-hours. Legacy completion dates taken from file timestamps are marked as such.
- Gray or missing data appear through coverage counts and empty views. Amber compute points indicate a known subtotal with missing inputs. The coverage figures distinguish exact values, reconstructed values, and missing records. Files with incomplete provenance can still contribute their available metrics to the catalog.

## Relative strength and efficiency

The fit uses Bradley–Terry with wins plus half the draws as the comparison score. Each match receives one pseudo-game split equally between candidates so that separated results have finite estimates. The report fits the full comparison graph for each compatible rules, komi, and search configuration. Disconnected components have independent zero points. A matching execution commit is independent of protocol compatibility. For a missing rules fingerprint, a rules fingerprint observed in the same frozen start corpus at the same komi can substantiate the protocol. Remaining unverifiable but identified legacy settings receive isolated protocol keys.

Arena outcome validation requires matching W/L/D and valid-game totals, a complete declared workload, and zero technical outcomes. Failed or technically incomplete records remain in the catalog and are excluded from fitting. Rating additionally requires checkpoint identities and protocol evidence. Same-model comparisons provide workload records.

The 95% Elo intervals use a linearized fit covariance. With sufficient verified color-swapped pairs, uncertainty is clustered by start and shared corpus. Aggregate-only comparisons use bounded-score intervals with at most half the game count treated as independent, and the Elo-contrast bounds allow dependence across aggregate reports. The fixed-reference chart uses paired-score intervals when available and an explicitly marked conservative bounded-score interval otherwise. Intervals are pointwise. They describe match uncertainty conditional on the protocol and the observed starting positions.

Efficiency uses consecutive eligible spans of at least three checkpoint transitions and 100 million known added self-play simulations. Each span stays within one rating component, with known incremental workload. The Elo contrast uses the covariance of the fitted endpoints. Elo per doubling additionally requires complete cumulative compute at both ends. Statistical intervals are conditional on the recovered compute values, which can include calculated counts. Signs and intervals can change between spans.

In the included snapshot, M289 through M304 shares a 64-simulation, komi 1.5 comparison protocol. The four earliest comparisons survive as durable supervisor summary/identity records. M304 also has the original report and per-game results. The current model’s training is shown through the latest checkpoint committed in the catalog. Later checkpoints can appear in the compute and configuration views while awaiting an Arena result.

## Tests

```bash
.venv/bin/python -m pytest -q tests/test_torus9_history.py
```
