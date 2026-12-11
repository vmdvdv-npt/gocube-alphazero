# Daoqi stage 3 — Torus9 CUDA benchmark

Measured on the Legion RTX 3060 Laptop GPU (6,144 MiB, driver 581.57, WSL2)
with a Ryzen 7 6800H and 16 logical CPUs. The benchmark used the [stage 2
CUDA build](stage2.md), the original b20c256 weights and Daoqi's native
Torus9 rules at komi 1.5. Stage 2's rules qualification still applies.
Arena estimates below are conditional on a future integration.

## Reproduction and provenance

```sh
.venv/bin/python -m tools.daoqi.benchmark --evaluation-id daoqi-stage3-rtx3060-20261211
```

Run from the PR worktree using the project's existing virtual environment.
When it lives in the main checkout, invoke that checkout's `.venv/bin/python`
by its absolute path.
Use a fresh evaluation ID for each invocation. The canonical resolver wrote
`runs/torus9/evaluations/daoqi-stage3-rtx3060-20261211/results/performance.json`.
The artifact contains positions, individual timings, GPU samples, exact options,
NN counters, raw heads and dependency and configuration hashes.

| Artifact | Identity |
| --- | --- |
| Performance JSON SHA-256 | `6d557c4ee7d9d8793c250b57036c4767b63ad51eb4292cbd84a1db399c92b265` |
| Daoqi source | `38e31dd05177a3fc6668c006eca74a4c9e983811` |
| CUDA executable SHA-256 | `3db816582164b46f1aacb8a7aa2a77a2f553d0799ce202bfdd631ed8da6703b2` |
| Original model SHA-256 | `cae4094428c02392875dba1275ef7884a3357f7a886bb87765eb68877877e549` |
| Benchmark script SHA-256 | `5686df3a0687b3bdbca82f2b82a62bb08c9a2b5898e799f825ddd9b31d57b0e2` |
| Base commit at execution | `3eac3469cef8b28b31d5acf84398fad04df810f0` |
| Toolchain | CUDA 12.9.1, NVCC 12.9.86, cuBLAS 12.9.1.4, cuDNN 8.9.7.29, native SM 86 |

## Method

Seven fixed legal histories span empty-board opening, tactical early and
midgame positions, and a synthetic 54-stone late position. Full MCTS used
the same mix at each budget. One analysis worker handles one position with
one search thread, and all workers feed one GPU inference thread. Capacity
and worker count were paired. Symmetry randomization, the NN cache and TF32
were disabled, and CUDA used NCHW. All full searches returned a final move
candidate and exactly the requested root visits.

Each configuration used a fresh Analysis process. The timed window started
after 24 serial one-visit warm-up requests and ended at the final response.
The harness subtracted the warm-up's 48 NN evaluations and 48 singleton
batches from the engine's shutdown counters. Inference throughput includes
JSON Analysis and two dependent NN evaluations per one-visit request. Full
MCTS throughput is the completed queue divided by wall time, including its
drain. Sequential move latency measures each request through its final
response. Parallel workers each have an independent tree even when a fixed
history reappears in the queue.

GPU percentages are means of in-window `nvidia-smi` device samples.
VRAM figures are sampled device peaks and increments above each pre-launch
baseline, which includes the desktop. WSL2 has no usable per-process VRAM
reading here. CPU is Daoqi user plus system CPU time divided by wall time.
100% means one logical CPU. Other GPU compute clients were screened through
the available `nvidia-smi` interface. The fixed late position is synthetic,
so the position mix cannot establish typical Arena game length. In-window
GPU temperature ranged from 44 to 87 °C.
Capacities ran in ascending order, with repeats in fresh processes.

## Sequential full search

Primary and repeat runs are pooled. Throughput is total completed visits
divided by total timed seconds.

| Precision | Visits | Moves | Mean ms/move | Median ms/move | Visits/s | GPU %¹ | Engine CPU %¹ | Peak VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 64 | 56 | 282.9 | 276.4 | 226.2 | 61 | 102 | 1933 |
| FP32 | 400 | 56 | 1686.6 | 1786.9 | 237.2 | 61 | 99 | 1933 |
| FP32 | 1000 | 56 | 4012.9 | 4393.4 | 249.2 | 60 | 100 | 1933 |
| FP16 | 64 | 56 | 422.7 | 418.2 | 151.4 | 35 | 99 | 1851 |
| FP16 | 400 | 56 | 2315.8 | 2385.4 | 172.7 | 35 | 99 | 1851 |
| FP16 | 1000 | 56 | 5412.9 | 6040.6 | 184.7 | 36 | 100 | 1851 |

¹ Pooled GPU samples and wall-time-weighted CPU utilization.

## Batch inference and full MCTS configurations

Speedup compares each full-search row with the pooled sequential rate at the
same budget and precision. The one-visit rows use capacity 1 inference as
baseline. Repeat rows show the second independent process. Baseline-adjusted
VRAM and remaining device VRAM use the individual run's baseline and peak.

| Precision | Capacity / workers | Visits | Run | Searches | Mean batch | NN eval/s | Searches/s | Visits/s | GPU % | CPU % | Peak / extra / free MiB | Speedup |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1 | 1 | inference | 512 | 1.00 | 211.7 | 105.854 | 105.9 | 59 | 100 | 1930 / 286 / 4214 | 1.00× |
| FP32 | 4 | 1 | inference | 512 | 2.00 | 346.9 | 173.471 | 173.5 | 79 | 122 | 1930 / 286 / 4214 | 1.64× |
| FP32 | 8 | 1 | inference | 512 | 3.98 | 484.9 | 242.459 | 242.5 | 78 | 137 | 1934 / 290 / 4210 | 2.29× |
| FP32 | 16 | 1 | inference | 512 | 7.94 | 718.4 | 359.183 | 359.2 | 78 | 173 | 1950 / 306 / 4194 | 3.39× |
| FP32 | 32 | 1 | inference | 512 | 15.75 | 908.6 | 454.293 | 454.3 | 83 | 218 | 1976 / 332 / 4168 | 4.29× |
| FP32 | 64 | 1 | inference | 512 | 31.03 | 1015.1 | 507.566 | 507.6 | 82 | 259 | 2016 / 372 / 4128 | 4.79× |
| FP32 | 1 | 64 | search | 28 | 1.00 | 226.2 | 3.542 | 226.7 | 62 | 99 | 1930 / 286 / 4214 | 1.00× |
| FP32 | 1 | 400 | search | 28 | 1.00 | 215.5 | 0.592 | 236.8 | 60 | 100 | 1930 / 286 / 4214 | 1.00× |
| FP32 | 1 | 1000 | search | 28 | 1.00 | 215.7 | 0.250 | 249.9 | 60 | 100 | 1930 / 286 / 4214 | 1.00× |
| FP32 | 4 | 64 | search | 28 | 1.99 | 335.6 | 5.252 | 336.2 | 80 | 104 | 1930 / 286 / 4214 | 1.49× |
| FP32 | 4 | 400 | search | 28 | 1.87 | 325.8 | 0.894 | 357.8 | 81 | 105 | 1930 / 286 / 4214 | 1.51× |
| FP32 | 4 | 1000 | search | 28 | 1.82 | 325.0 | 0.377 | 377.2 | 80 | 106 | 1930 / 286 / 4214 | 1.51× |
| FP32 | 8 | 64 | search | 28 | 3.61 | 485.6 | 7.600 | 486.4 | 82 | 107 | 1934 / 290 / 4210 | 2.15× |
| FP32 | 8 | 400 | search | 28 | 3.46 | 495.4 | 1.362 | 544.9 | 85 | 107 | 1934 / 290 / 4210 | 2.30× |
| FP32 | 8 | 1000 | search | 28 | 3.27 | 491.7 | 0.571 | 570.6 | 83 | 108 | 1936 / 292 / 4208 | 2.29× |
| FP32 | 16 | 64 | search | 35 | 7.00 | 726.3 | 11.348 | 726.3 | 83 | 110 | 1952 / 307 / 4192 | 3.21× |
| FP32 | 16 | 400 | search | 35 | 6.48 | 704.0 | 1.932 | 772.8 | 88 | 110 | 1952 / 307 / 4192 | 3.26× |
| FP32 | 16 | 1000 | search | 35 | 6.45 | 706.9 | 0.821 | 821.0 | 89 | 111 | 1952 / 307 / 4192 | 3.29× |
| FP32 | 32 | 64 | search | 70 | 15.84 | 1206.7 | 18.906 | 1210.0 | 87 | 117 | 1978 / 333 / 4166 | 5.35× |
| FP32 | 32 | 400 | search | 70 | 14.91 | 1145.0 | 3.143 | 1257.2 | 90 | 116 | 1978 / 333 / 4166 | 5.30× |
| FP32 | 32 | 1000 | search | 70 | 14.51 | 1074.0 | 1.245 | 1245.2 | 90 | 115 | 1978 / 333 / 4166 | 5.00× |
| FP32 | 64 | 64 | search | 133 | 32.68 | 1726.1 | 27.021 | 1729.4 | 92 | 130 | 2018 / 373 / 4126 | 7.64× |
| FP32 | 64 | 400 | search | 133 | 31.87 | 1365.7 | 3.754 | 1501.6 | 92 | 114 | 2018 / 373 / 4126 | 6.33× |
| FP32 | 64 | 1000 | search | 133 | 29.92 | 1413.4 | 1.641 | 1641.1 | 92 | 120 | 2019 / 374 / 4125 | 6.59× |
| FP32 | 1 | 64 | repeat | 28 | 1.00 | 225.7 | 3.527 | 225.7 | 60 | 106 | 1933 / 287 / 4211 | 1.00× |
| FP32 | 1 | 400 | repeat | 28 | 1.00 | 216.1 | 0.594 | 237.5 | 62 | 98 | 1933 / 287 / 4211 | 1.00× |
| FP32 | 1 | 1000 | repeat | 28 | 1.00 | 214.0 | 0.248 | 248.5 | 60 | 100 | 1933 / 287 / 4211 | 1.00× |
| FP32 | 8 | 64 | repeat | 28 | 3.58 | 496.7 | 7.778 | 497.8 | 82 | 106 | 1937 / 291 / 4207 | 2.20× |
| FP32 | 8 | 400 | repeat | 28 | 3.45 | 539.4 | 1.484 | 593.5 | 83 | 111 | 1937 / 291 / 4207 | 2.50× |
| FP32 | 8 | 1000 | repeat | 28 | 3.27 | 512.1 | 0.594 | 594.3 | 83 | 108 | 1937 / 291 / 4207 | 2.38× |
| FP32 | 64 | 64 | repeat | 133 | 32.45 | 1625.1 | 25.425 | 1627.2 | 91 | 126 | 2019 / 373 / 4125 | 7.19× |
| FP32 | 64 | 400 | repeat | 133 | 31.53 | 1397.8 | 3.841 | 1536.3 | 93 | 118 | 2019 / 373 / 4125 | 6.48× |
| FP32 | 64 | 1000 | repeat | 133 | 30.60 | 1395.8 | 1.620 | 1619.9 | 92 | 120 | 2019 / 373 / 4125 | 6.50× |
| FP16 | 1 | 1 | inference | 512 | 1.00 | 145.5 | 72.740 | 72.7 | 36 | 100 | 1851 / 205 / 4293 | 1.00× |
| FP16 | 4 | 1 | inference | 512 | 1.93 | 362.8 | 181.411 | 181.4 | 42 | 134 | 1851 / 205 / 4293 | 2.49× |
| FP16 | 8 | 1 | inference | 512 | 3.86 | 666.7 | 333.353 | 333.4 | 48 | 169 | 1851 / 205 / 4293 | 4.58× |
| FP16 | 16 | 1 | inference | 512 | 7.82 | 1223.3 | 611.668 | 611.7 | 58 | 235 | 1853 / 207 / 4291 | 8.41× |
| FP16 | 32 | 1 | inference | 512 | 15.75 | 1749.3 | 874.626 | 874.6 | 54 | 337 | 1865 / 219 / 4279 | 12.02× |
| FP16 | 64 | 1 | inference | 512 | 32.00 | 2190.1 | 1095.041 | 1095.0 | 58 | 449 | 1879 / 233 / 4265 | 15.05× |
| FP16 | 1 | 64 | search | 28 | 1.00 | 152.0 | 2.385 | 152.6 | 35 | 99 | 1851 / 205 / 4293 | 1.01× |
| FP16 | 1 | 400 | search | 28 | 1.00 | 154.0 | 0.424 | 169.7 | 35 | 99 | 1851 / 205 / 4293 | 0.98× |
| FP16 | 1 | 1000 | search | 28 | 1.00 | 158.7 | 0.184 | 184.0 | 36 | 100 | 1851 / 205 / 4293 | 1.00× |
| FP16 | 4 | 64 | search | 28 | 1.98 | 347.0 | 5.432 | 347.6 | 37 | 107 | 1851 / 205 / 4293 | 2.30× |
| FP16 | 4 | 400 | search | 28 | 1.87 | 312.5 | 0.859 | 343.5 | 37 | 105 | 1851 / 205 / 4293 | 1.99× |
| FP16 | 4 | 1000 | search | 28 | 1.81 | 316.2 | 0.367 | 366.7 | 38 | 106 | 1851 / 205 / 4293 | 1.99× |
| FP16 | 8 | 64 | search | 28 | 3.69 | 680.0 | 10.673 | 683.1 | 45 | 111 | 1851 / 204 / 4293 | 4.51× |
| FP16 | 8 | 400 | search | 28 | 3.48 | 685.1 | 1.882 | 752.8 | 46 | 116 | 1851 / 204 / 4293 | 4.36× |
| FP16 | 8 | 1000 | search | 28 | 3.28 | 613.8 | 0.713 | 712.9 | 46 | 110 | 1851 / 204 / 4293 | 3.86× |
| FP16 | 16 | 64 | search | 35 | 7.05 | 1209.0 | 18.866 | 1207.4 | 54 | 124 | 1853 / 206 / 4291 | 7.97× |
| FP16 | 16 | 400 | search | 35 | 6.72 | 1167.3 | 3.210 | 1283.8 | 54 | 117 | 1853 / 206 / 4291 | 7.43× |
| FP16 | 16 | 1000 | search | 35 | 6.64 | 1045.6 | 1.215 | 1215.5 | 49 | 115 | 1853 / 206 / 4291 | 6.58× |
| FP16 | 32 | 64 | search | 70 | 15.92 | 1935.4 | 30.281 | 1938.0 | 64 | 122 | 1865 / 218 / 4279 | 12.80× |
| FP16 | 32 | 400 | search | 70 | 15.17 | 2066.7 | 5.677 | 2270.8 | 64 | 128 | 1865 / 218 / 4279 | 13.15× |
| FP16 | 32 | 1000 | search | 70 | 14.27 | 2085.1 | 2.418 | 2418.0 | 69 | 130 | 1865 / 218 / 4279 | 13.09× |
| FP16 | 64 | 64 | search | 133 | 32.23 | 3026.1 | 47.299 | 3027.2 | 75 | 146 | 1879 / 232 / 4265 | 19.99× |
| FP16 | 64 | 400 | search | 133 | 31.78 | 2977.7 | 8.186 | 3274.6 | 74 | 137 | 1879 / 232 / 4265 | 18.96× |
| FP16 | 64 | 1000 | search | 133 | 30.07 | 2873.4 | 3.335 | 3335.1 | 74 | 140 | 1879 / 232 / 4265 | 18.05× |
| FP16 | 1 | 64 | repeat | 28 | 1.00 | 149.3 | 2.347 | 150.2 | 35 | 99 | 1851 / 205 / 4293 | 0.99× |
| FP16 | 1 | 400 | repeat | 28 | 1.00 | 159.9 | 0.440 | 175.9 | 36 | 99 | 1851 / 205 / 4293 | 1.02× |
| FP16 | 1 | 1000 | repeat | 28 | 1.00 | 159.7 | 0.185 | 185.5 | 36 | 100 | 1851 / 205 / 4293 | 1.00× |
| FP16 | 8 | 64 | repeat | 28 | 3.64 | 601.9 | 9.420 | 602.9 | 44 | 111 | 1851 / 205 / 4293 | 3.98× |
| FP16 | 8 | 400 | repeat | 28 | 3.47 | 623.7 | 1.710 | 684.0 | 44 | 110 | 1851 / 205 / 4293 | 3.96× |
| FP16 | 8 | 1000 | repeat | 28 | 3.28 | 608.5 | 0.707 | 706.8 | 45 | 114 | 1852 / 206 / 4292 | 3.83× |
| FP16 | 64 | 64 | repeat | 133 | 32.59 | 2961.2 | 46.307 | 2963.7 | 75 | 147 | 1880 / 232 / 4264 | 19.58× |
| FP16 | 64 | 400 | repeat | 133 | 31.48 | 2980.9 | 8.193 | 3277.3 | 77 | 136 | 1880 / 232 / 4264 | 18.97× |
| FP16 | 64 | 1000 | repeat | 133 | 30.08 | 2912.9 | 3.379 | 3378.8 | 74 | 142 | 1880 / 232 / 4264 | 18.29× |

## FP16 numerical comparison

Both runs used fixed symmetry 0, the same seven histories and a singleton
batch through the raw GTP NN interface. The comparison verifies identical
head dimensions and policy legality masks, then compares printed values.
The worst entry and its position are shown for each head. The stage 2
thresholds were set for cross-backend FP32 qualification. GTP prints policy
and value to six decimal places, ownership to seven, and score to three.

| Head | Max absolute difference | Position | Stage 2 tolerance |
| --- | ---: | --- | ---: |
| policy | 0.000287 | historical-superko | 0.0001 |
| value | 0.000312 | historical-superko | 0.0001 |
| ownership | 0.0006762 | late-54 | 0.0002 |
| score | 0.016 | historical-superko | 0.003 |
| score_squared | 0.478 | historical-superko | 0.02 |

FP16 exceeded the stage 2 FP32 cross-backend tolerances on this fixture set.
The highest-probability policy index agreed on all seven positions.
Use FP32 for the stage 2 numerical contract. FP16 is a throughput candidate
if a future qualification can accept the measured differences.

## Recommended operating points

- **Highest measured throughput at 400 visits** — FP16 with capacity
  and analysis workers both set to 64 reached 8.190
  completed searches/s, with a sampled device peak of 1880 MiB
  across the configuration's runs.
- **Fastest FP32 configuration** — FP32,
  capacity 64, 64 analysis workers and one search thread per worker.
  Pooled throughput at 400 visits was 3.797 searches/s, or 6.40× the
  sequential FP32 rate. Peak sampled device VRAM was 2019 MiB.
- **Lower-memory starting point for shared GPU work** — FP32,
  capacity 8 and 8 analysis workers, one search thread each.
  Pooled throughput at 400 visits was 1.421 searches/s.
  The device peak across this setting's runs was 1937 MiB,
  leaving 4207 MiB sampled free. This saves 82 MiB of sampled peak device
  VRAM compared with the fastest FP32 configuration. Actual headroom and throughput depend on GoCube's allocator
  and scheduling and require a separate joint measurement.

## Conditional Arena duration estimates

Assume 120 total plies per game, 60 Daoqi decisions per game, enough
concurrent games to sustain the measured worker count, and identical visit
budgets for Daoqi's turns. With measured Daoqi full-search rate `r`, Daoqi's
exclusive GPU time is `games × 60 / r`. The illustrative shared-GPU wall
time divides this by 0.5, assuming half the effective GPU time goes to
Daoqi and GoCube finishes its turns within the other half. This assumes
constant throughput during each share and omits queue starvation, setup,
logging and adjudication. The game length and GoCube service time are assumptions. The estimates scale linearly with the number of Daoqi moves.

| Games | Visits | Daoqi exclusive GPU hours (FP32 / 64) | Daoqi exclusive GPU hours (FP32 / 8) | Illustrative shared wall hours (FP32 / 8) |
| ---: | ---: | ---: | ---: | ---: |
| 192 | 64 | 0.12 | 0.42 | 0.83 |
| 192 | 400 | 0.84 | 2.25 | 4.51 |
| 192 | 1000 | 1.96 | 5.50 | 10.99 |
| 768 | 64 | 0.49 | 1.66 | 3.33 |
| 768 | 400 | 3.37 | 9.01 | 18.02 |
| 768 | 1000 | 7.85 | 21.98 | 43.97 |
