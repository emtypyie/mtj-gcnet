# Overnight MTJ chip-aware refinement at scale (win-4050, 12-13 Dec 2026)

Hardware: RTX 4050 Laptop (6 GB), CUDA 12.6, i5-13420H, Windows. Runs detached through
`code/hw_night.ps1`; judged with the full `gcnet/mtj.py` simulator through `scripts/14_mtj_sweep.py`.
Reference float net = `code/checkpoints/gcnet_big_refined2.pt` (134.5k km median on the 500 held-out
`zoh` starts). This is the **non-margin** chip-aware line, kept so it can be compared against the new
T x 1.10 margin task at equal training.

## What ran

Two chip-aware refinements were queued after the big float net:

1. **Step 1, `gcnet_big_hw_w8.pt`** - fast stand-in (`--standin fast`), 8-bit weights only
   (ideal DAC/ADC, no spread, no read noise), init `gcnet_big_refined2.pt`, lr 3e-6.
   - 80 iterations, 1591 s on the 4050. Best fast-stand-in val: 1.435M km mean / 1.277M median
     (before: 72.46M). No oscillation.
2. **Step 2, `gcnet_big_hw_combo.pt`** - exact stand-in (`--standin exact`, full `mtj.py` forward
   + straight-through gradients), DAC 10 / ADC 12 / per-column ADC range / device sigma 0.01 /
   read noise 0.005, init `gcnet_big_hw_w8.pt`, lr 3e-6, planned 400 steps.
   - Best exact val **55.41M km** (median 55.67M) at **iter 130**, then it climbed
     (58-71M by iter ~190). Per the loss-oscillation rule the run was stopped and relaunched at
     **half lr 1.5e-6** from the iter-130 snapshot; it plateaued around **~61M** and never beat
     iter 130. The machine/session then ended overnight. The **iter-130 snapshot was restored as
     the best combo checkpoint** (no later value beat it).

## Results (full simulator, `14_mtj_sweep.py`)

### Step 1: chip-aware 8-bit, ideal chip (`w8_check.csv`)
`--weight-bits 8 --dac-bits none --adc-bits none --device-sigma 0 --read-noise 0`, 3 chips x 100.

| net on ideal 8-bit chip | median miss | p95 | vel (med) | diverged |
|---|---|---|---|---|
| big refined2, untrained, force-quantized to 8 bit (pilot) | ~72M km | - | - | - |
| **chip-aware w8 (step 1)** | **1.365M km** | 2.26M | 117 m/s | 0 |

Deterministic (no noise/spread) and stable. ~53x better than the untrained 8-bit net. A cloud CPU
pilot of the same idea reached 626k km (300 steps, different seed/config); both show chip-aware
8-bit training works.

### Step 2: combo net, spread on (`combo_check.csv`)
DAC 10 / ADC 12 / per-column / read noise 0.005, 5 chips x 100 flights per sigma. The restored
best (iter-130) checkpoint is judged:

| device sigma | median miss (mean of 5 chips) | median of chips | min | max | vel (med) | diverged |
|---|---|---|---|---|---|---|
| 0.00 | 7.01M km | 7.12M | 6.49M | 7.74M | 269 m/s | 0 |
| 0.01 | 42.3M km | 32.3M | 6.38M | 105M | 2880 m/s | 0 |
| 0.02 | 49.4M km | 43.6M | 5.09M | 107M | 2890 m/s | 0 |

**This is a limited/negative result.** With the combo config the net no longer improves much and is
very unstable across chips: per-chip medians swing from ~6M to ~105M km. Device spread dominates;
training with spread 1% in the loop did not tame it, and the exact-stand-in optimisation did not
converge (best val 55M, oscillating).

## Key methodological finding: the checkpoint is not the float net

Both chip-aware nets leave their **latent (de-quantized) float weights** badly degraded, because STE
lets the float weights drift while only the *quantized* weights are trained to behave:

- `gcnet_big_hw_w8.pt` flown in **float** (`04_fly.py --mode zoh`): **62.65M km** median.
- `gcnet_big_hw_combo.pt` flown in **float** (`14_mtj_sweep.py` float row): **65.93M km** median.

These numbers are meaningless as performance; the deployed model is the **quantized** weight map.
**Always judge these checkpoints through `14_mtj_sweep.py` with the matching quantizer, never via
`04_fly.py` in float.** This must be stated wherever the chip-aware checkpoints are used.

## Scoring under the frozen tolerance (mema, 13 Dec)

Frozen: task = T x 1.10 margin; a flight succeeds if its final miss < **300,000 km**; score each chip
by the % of flights arriving. Re-scored at 300k:

- Ideal 8-bit w8 net: median 1.365M km >> 300k, so ~0% of flights arrive. Needs the time margin.
- Combo net: medians 7-49M km, ~0% arrive.

So the **non-margin chip-aware line does not meet the frozen tolerance**. It is the baseline against
which the T x 1.10 margin + spread-aware chip-aware training (the current win-4050 task)
is to be compared. The robustness pilot already shows
the margin route is the one that works on quantisation (T x 1.10, chip-aware 8-bit: 280k km median on
an ideal 8-bit chip), while spread/read noise remain the hard limiter.

## Files
- Checkpoints: `code/checkpoints/gcnet_big_hw_w8.pt` (sha256 `0de44667...416c97`),
  `code/checkpoints/gcnet_big_hw_combo.pt` (sha256 `1c9ce398...e26dab`).
- Raw data: `docs/review/artifacts/hw-refine/` (`w8_check.csv`, `combo_check.csv`,
  `gcnet_big_hw_w8_summary.json`, `gcnet_big_hw_combo_summary.json`, `gcnet_big_hw_w8_history.csv`).
- Driver: `code/hw_night.ps1`.

## Next
- Run the frozen margin task on the 4050: `18_margin_data.py --k 1.10` at 100k, the margin float net
  via `19_margin_pilot.py --arm 1.10`, then chip-aware runs (a) fast 8-bit, (b) exact + spread from
  (a), scored with `14_mtj_sweep.py --margin 1.10 --tol-km 300000`. Compare margin vs non-margin at
  equal training (this note is the non-margin arm).
- Treat device spread / read noise, not quantisation, as the RQ2 bottleneck.
