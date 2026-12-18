# Margin task (T x 1.10): float net, 8-bit chip, spread wall, per-chip calibration

Date: 13 Dec 2026, evening IST. Machine: win-4050 (RTX 4050 6 GB, i5-13420H).
Task (frozen): T x 1.10 time margin, g = 0.882939 (design thrust), T = 37.266062 TU.
Success gate: per-flight final position miss < 300,000 km; chips scored by % of flights that arrive.
Data: `runs/big_m110` (100k margin trajectories + 1k eval).

## 1. Float margin network (no chip)

Warm start `gcnet_big_refined2.pt` (margin time, tau = g) -> BC -> float Neural-ODE refine ->
Adam polish at dt 0.01.

| stage | held-out eval, 500 starts (zoh, dt 0.01) | median | mean | p95 | vel median | arrived |
|---|---|---|---|---|---|---|
| BC + line-search refine | `arm1.10_warm/refined.pt` | 9,260 km | 10,826 km | 21,124 km | 2.25 m/s | 100% |
| Adam polish (150 it, dt 0.01) | `arm1.10_warm/polished.pt` | 6,117 km | 7,356 km | 16,084 km | 1.34 m/s | 100% |

The line-search refine stopped at iter 100 ("learning rate exhausted", 2277 s); the Adam polish
ran 4448 s and its validation was still improving slowly at iter 150 (mean 7,441 km). So this is
the float reference; no chip error yet. BC val cosine 5.003e-05.

## 2. 8-bit chip-aware net (weights only, ideal DAC/ADC)

`scripts/15_hw_refine.py --standin fast --weight-bits 8 --dac-bits none --device-sigma 0`, init the
polished float margin net, 300 iters, lr 3e-6, batch 256, GPU (2115 s). Best at iter 100:
fast-stand-in val mean 135.3k km / median 132.1k km (from 28.2M before). Later validations
oscillated (135k <-> 281k); the best snapshot is restored (`gcnet_m110_hw_w8.pt`).

Full `mtj.py` simulator, ideal 8-bit weights, no DAC/ADC quantisation, sigma 0, read noise 0,
5 chips x 100 held-out flights (deterministic, so all chips identical):

- median **136,764 km**, p95 **167,003 km**, velocity median 46.7 m/s, 0 diverged,
  **100% of flights under 300,000 km**.

So the all-digital 8-bit crossbar path meets the frozen gate. The net's latent float weights are
not meaningful (23-47M km); this is the known STE artefact - always judge the quantised chip.

## 3. Device spread is the wall

Same 8-bit net, ideal DAC/ADC, read noise 0, only log-normal per-cell device spread on:

| device sigma | per-chip arrival fraction | mean |
|---|---|---|
| 0 | 1.00, 1.00, 1.00, 1.00, 1.00 | **100%** |
| 0.5% | 0.00, 0.78, 0.00, 0.00, 0.02 | 16% |
| 1% | 0, 0, 0, 0, 0 | 0% |
| 2% | 0, 0, 0, 0, 0 | 0% |

Adding DAC 10 / ADC 12 (per-column range) and read noise 0.5% on top of sigma 1% (the "combo"
chip) gives 6-68M km, 0% arrived. The spread is per-cell log-normal, so it accumulates over the
thousands of bit-cell weights; a few tenths of a percent already moves the final state by millions
of km over the 5-year flight. This is the RQ2 bottleneck, not the bit width.

## 4. Spread-trained chip-aware refinement: negative

`scripts/15_hw_refine.py --standin exact`, from the 8-bit weights-only net, DAC 10 / ADC 12 /
per-column, sigma 1% / read noise 0.5%, lr 1.5e-6, batch 256, GPU. 400 iters requested; validation
mean plateaued and did not converge:

- step 10: 54.7M km; 100: 49.9M; 120: 48.2M; 130: 46.8M; 150: 46.8M.
- Stopped at ~step 155 (frozen gate is 300k). This matches the 12-13 Dec overnight run
  (exact stand-in plateaued 55-61M km). Training the constant weights to be robust to a fresh
  random chip each step does not beat the spread penalty at this lr/steps.

Conclusion: a globally spread-robust net is not reachable with this budget; the reference net is
excellent *without* analogue spread (100% at 300k) and fails once device spread is on.

## 5. Per-chip calibration (`scripts/27_chip_finetune.py`, the one on `main`)

If the chip is known at deployment, calibrate the weights for THAT chip. The script wraps
`gcnet/immunity.py`: `build_chip` builds one fixed, seeded device realisation (8-bit differential
bit-sliced); `_ChipCodes` measures every cell in both states (P and AP); `chip_finetune` then refines
the net with straight-through gradients against this chip's effective weights for the current
codes, re-programs the final codes, and keeps the best validation (median miss over the last 100
training-pool starts). `--exact` makes the forward pass the full `mtj.py` simulator (DAC/ADC, row
groups), so the fine-tune sees the real quantisation; the backward stays straight-through.

One `--sigma` per invocation, so the grid is two runs (0.5% and 1%):

```
python scripts/27_chip_finetune.py --net runs/big_m110/gcnet_m110_hw_w8.pt --data big_m110 \
  --sigma 0.005 --chips 0 1 2 3 --iters 300 --lr 1e-5 --batch 64 --exact \
  --eval-read-noise 0.0 0.005 --eval-n-reads 1 16 100 --n 100 --eval-offset 500 \
  --threads 6 --out runs/big_m110/mtj_sweep/rq_m110_chipfine_005.csv     # then --sigma 0.01 -> _010
```

- 8-bit weights, TMR 1.5, ideal DAC/ADC (`--dac none --adc none`), no spread, no read noise during
  training; 300 exact iters, batch 64, lr 1e-5.
- read averaging 16 and 100 reads via `--eval-n-reads`. This uses the model's real read path:
  `mtj.py` repeats the crossbar read `n_reads` times and averages the ADC codes, so it is *not* the
  `read_noise/sqrt(n)` shortcut; scores are identical in distribution but 100 reads costs ~100x at
  judging.
- `--eval-offset 500 --n 100` scores eval starts 500-599, past the 500 used for validation, so the
  scored starts are fresh. `before` = the uncalibrated net on the same chip/starts; `after` = the
  calibrated net.
- The judge writes `median_km`, `pct_arrived` (the frozen < 300k), `pct_under_710k`,
  `vel_median_ms`, `finetune_seconds`.
- CPU-only (the `mtj.py` noise uses CPU generators), `--threads 6` here.

Results are in `docs/review/artifacts/margin-chip-aware/rq_m110_chipfine_005.csv` and
`..._010.csv` (copied from `runs/big_m110/mtj_sweep/`). This is the per-chip calibration arm; it is
the cheapest route to a usable chip if the deployment chip is characterised.

## 6. Files

- Float margin: `runs/cloud_margin/arm1.10_warm/{bc,refined,polished}.pt`, `refine_*.csv`,
  `log.json`, `polish_log.json`.
- 8-bit chip-aware: `runs/big_m110/gcnet_m110_hw_w8.pt` (STE net; judge via the chip sim).
- Full-sim judges: `runs/big_m110/mtj_sweep/{rq_m110_w8_ideal, rq_m110_w8_sigma,
  rq_m110_w8_combo, rq_m110_chipfine}.csv`.
- New script: `scripts/27_chip_finetune.py`. Small fix: `gcnet/robust.py` `fly_tv` built the target
  on CPU; now on `x.device` (needed for GPU scoring).

## 7. Next

- Read the per-chip calibration grid when it finishes; report % arriving at 300k for sigma 0.5/1%
  and 16/100 reads.
- If per-chip calibration works, the deployment story is "characterise the chip, calibrate per
  chip"; if not, the margin task is out of reach with cell spread above ~0.1-0.2% and the honest
  result is the ideal-chip 100% plus the spread tolerance curve.
- Re-score every earlier 710k-based MTJ result at the frozen 300k gate.
