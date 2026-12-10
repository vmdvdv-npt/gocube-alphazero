# External Go 9×9 benchmarks

Open the [standalone history report](../report.html#external-benchmarks) in a browser. GitHub shows the file as source, so open the checkout’s copy or download it. The [research report in Russian](ANALYSIS_RU.md) records the interpretation and the snapshot used for its numbers.

```sh
.venv/bin/python -m gocube_history report
.venv/bin/python -m gocube_history update
```

Both commands read the same committed benchmark inputs offline. The report command uses the saved GoCube catalog. The update command refreshes it from existing evidence first. The amber marker is the selected lineage's recovered self-play simulation subtotal. A warm-start x-axis starts at the handoff, so the marker appears only on from-scratch axes with available simulations.

## Sources and regeneration

| Input | Retained evidence |
| --- | --- |
| RGSC, arXiv:2602.20809v1, Fig. 4(a) and 5 | SVG line vertices and confidence polygons at the 3,000 and 5,000 optimizer-update grids. |
| MiniZero, arXiv:2310.11305v3, Fig. 3 | SVG line vertices cross-checked against observation-marker anchors, with confidence polygons at 21 checkpoints per series, every 3,000 updates. |
| AlphaZero PyTorch, logs/go/9x9 on the pinned commit | Published evaluation and training rows joined on checkpoint update. |
| Pgx, NeurIPS 2023, Fig. 5 | PDF vector endpoints of the standard-error polygon for Go. The midpoint recovers the mean, including points where the center line is clipped. |

[benchmarks.json](benchmarks.json) pins the public inputs by SHA-256 and records the study, version, method, units, conversion, accuracy, protocol and limitations. The SVG extractors check the viewBox and the transforms of the selected marks. Each line and interval shares local SVG coordinates with the ticks used for calibration. The original point arrays or evaluation logs for the RGSC, MiniZero and Pgx plots were unavailable in the public source trees consulted. Two decimal places reflect coordinate rounding. Sampling uncertainty comes from the authors’ evaluation.

To reproduce [points.json](points.json), install PyMuPDF in an isolated Python environment for PDF extraction. The report commands do not require it. Run the extractor with that environment’s interpreter.

```sh
python docs/torus9-history/external/extract.py /tmp/gocube-benchmark-inputs --download
```

Omit the download flag to reuse local inputs. A source change fails checksum verification. Review source provenance and calibration before updating the checksum. The repository stores extracted numbers with links to originals.

## Adding a study

1. Add the study, its pinned asset and a unique series key to the manifest. Supply stage, rating scale, original axis unit, strength metric, evaluation protocol, uncertainty type and provenance. Point quality is one of `original_numeric`, `vector_extracted`, `raster_digitized`, `derived_estimate` or `unknown`.
2. Add the parsing method to the extractor and regenerate the points. Each point needs `x` and `y`. Add `lo` and `hi` when the source supplies intervals and record their meaning. Keep points on the evaluation grid.
3. Add the budget rule with `kind`, point `field`, `numerator`, `denominator` and a human-readable `formula`. The kinds are `counted`, `nominal` and `derived_estimate`. Use `null` for an unknown simulation conversion. Preserve games, positions and GPU-hours in the original units.
4. Enable rates only for a credible longitudinal strength metric with a simulation axis. Record the rate window thresholds. For fixed-opponent scores, document the stable protocol and set `fixed_opponent_score` with points as proportions. The loader converts interior scores to Elo for rates. Exact 0% and 100% are censored. The plot and published bounds keep the original score unit.
5. Regenerate the HTML, verify it offline and update the research report if the interpretation changes.

External rate windows advance from each accepted endpoint to the first subsequent point that satisfies both the minimum number of observations and the minimum simulation increment. Rates use endpoint ΔElo per increment or per budget doubling. A doubling rate requires positive starting compute. The slowdown plot divides signed rates by a selected early positive rate within the same series. GoCube retains its independent Arena components and their existing interval estimates. The near-budget table uses observations in a fixed ±30% band and performs no extrapolation.
