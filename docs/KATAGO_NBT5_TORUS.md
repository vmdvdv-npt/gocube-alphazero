# KataGo compact NBT5 for Golden torus

**Architecture:** `KataGoNBT5-Torus-5CH-MLV`, 5 outer blocks, width 192. One set of
weights supports square 9/13/16/19, komi 1.5 through 6.5 in unit increments.
This is a train-from-scratch architecture, not the larger TF2 10x384 network o
a converted planar KataGo checkpoint. The V5 model remains unchanged.

**Preserved core:** [upstream preset b5c192h3nbttfrs-fson-silu-rsnh](https://github.com/lightvector/KataGo/tree/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb).
Each residual bottleneck enters at 192, projects to 96, applies two pre-RMSNorm
attention/SwiGLU units (3 heads of 32, FFN width 256), then returns to 192.
The outer fixed-scale affine normalizations, inner normalizations and final
per-sample spatial RMSNorm are distinct. There are no BatchNorm running statistics.

**Torus-specific changes:** 3x3 circular five-plane stem instead of planar inputs;
existing GoCube globals for board size and signed komi, and V5 policy (including
PASS), WDL, ownership, score and integer area heads. For each axis, the eight
rotary phase pairs use integer frequencies k=1..8 in units of 2*pi/N.
A full circuit of N intersections changes each phase by an integer multiple of
2*pi, so attention respects wraparound. The even-board Nyquist frequency can be
represented without choosing a shortest direction. This guarantees translation
equivariance up to floating-point roundoff, not rotation invariance or playing
strength. Geometry and komi are rebuilt per board view; Adam moments and all
1,423,827 trainable parameters are shared across same-size batches.

**Direct numerical check:** after mapping the core weights and replacing only
upstream's planar phase tables by toroidal ones, all five residual blocks match
upstream's CPU FP32 implementation exactly in the tested cases on 9, 16 and
19. Final normalization and SiLU agree to within 1e-6 absolute. The core and
final normalization have 1,295,424 parameters in both implementations. Reproduce
with the command at the top of `tools/verify_katago_nbt_core.py` and the pinned upstream checkout.
KataGo is not a runtime dependency.

**Isolated laptop benchmark:** RTX 3060 Laptop 6 GiB, torch 2.4.1+cu124,
FP32/TF32 disabled. Medians of five synchronized iterations after warm-up;
CUDA Graph for batched neural evaluation, eager forward+backward+Adam on a
synthetic five-head objective for training. No optimizer step on production
weights. These are positions per second, **not games per hour**, and omit
data loading, search, validation and checkpoint writes.

| Board | V5 inference B64 | NBT inference B64 | V5 training | NBT training |
| --- | ---: | ---: | ---: | ---: |
| 9x9 | 8,889 | 6,144 | 2,332 (B128) | 1,533 (B128) |
| 13x13 | 5,582 | 3,087 | 1,716 (B128) | 846 (B128) |
| 16x16 | 3,777 | 2,042 | 1,207 (B128) | 552 (B128) |
| 19x19 | 2,737 | 1,288 | 799 (B64) | 340 (B64) |

The pure inference graph capture was verified against eager output with changed inputs.
The existing production forward/backward training-graph fast path is restricted
to the exact V5 class; NBT training uses ordinary eager autograd. No training
graph acceleration or end-to-end self-play speedup is claimed.

On 19x19, NBT training at B128 exceeded the conservative 85% per-process VRAM
cap in both a full sweep and a fresh 19-only process. B64 passed, with about
2,547 MiB peak allocated and 5,218 MiB reserved by the allocator. This is not
the size of the weights. For a first mixed-board pilot including 19x19 on this
device, use at most B64 with headroom; recheck actual trainer memory. A smalle
batch may be needed with more buffers/processes. Run
`python -m tools.benchmark_katago_nbt` in an idle GPU window; repeat with
`--sizes 19 --train-batch 64`.

For the supported operator path and replay safeguards see the
[Orchestrator V2 launch guide](orchestrator-v2/ORCHESTRATOR_V2_LAUNCH_GUIDE.md).
No playing-strength or learning-curve claim follows from shape, parity,
native search integration or the timing benchmark.

## Win probability

For new NBT5 models, search uses the integer area distribution at every
supported komi (`area-tail-all-komi-v1`). If M is own minus opposing area
before komi, Black wins for M > komi and White wins for M > −komi.
A draw has zero mass at half-integer komi. The reported Brier score uses
the actor's WDL probabilities. For each evaluated size and komi the
`by_condition` table in offline validation and test results also reports
`brier_wdl` from the direct head and `brier_area` from the area distribution.
Each score averages the sum of squared probability errors across win,
draw and loss per position (range 0 to 2, lower is better). For new NBT5
actors `brier` equals `brier_area`. For legacy actors at 1.5 it equals
`brier_wdl`. The direct WDL head still receives its own
cross-entropy loss. No loss weights changed.

Checkpoint hashes include the search mode. Older NBT5 actors retain their
recorded direct WDL at 1.5 and area tails elsewhere, including after board
transfer, resume and fine-tuning. V5 and archival ResTNet retain their own
behavior. The new rule alone does not establish better calibration or Elo.

## Synthetic transfer experiment

Run `PYTHONPATH=. python tests/nbt5_transfer_probe.py` on CPU. The experiment
starts with three fresh initializations (17, 29, 41). For each initialization,
two independent copies train only the policy objective on 9×9 or 13×13
(64 Adam steps, batch 8, learning rate 0.0003, komi 1.5). The label is the
only immediate capture. A second opponent stone has two liberties. The
rules engine verifies the capture. Evaluation holds out the four diagonal
decoy offsets (±4, ±4) and uses the same 32 cases on each board, balanced
across colors and directions. Each case also has a translated copy with
the capturing move across the seam.

Correct top-ranked legal moves, including PASS among the choices, on CPU
with PyTorch 2.4.1. Each cell counts the same 32 cases across three seeds.

| Training board | 9×9 | 13×13 | 16×16 | 19×19 |
|---|---:|---:|---:|---:|
| Untrained | 4/96 | 4/96 | 4/96 | 4/96 |
| 9×9 | 76/96 | 73/96 | 73/96 | 72/96 |
| 13×13 | 74/96 | 75/96 | 75/96 | 73/96 |

Seam copies gave identical counts for each seed and size and are excluded
from the denominators. The probe shows transfer of this local tactic.
The cases are correlated, the boards sparse and komi fixed. This does
not measure long-range reading, full-game strength or value calibration.
