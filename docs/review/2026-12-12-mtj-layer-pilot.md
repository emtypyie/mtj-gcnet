# MTJ crossbar layer: first build and pilot sweep (12 Dec 2026)

Code: `code/gcnet/mtj.py` (model), `code/scripts/14_mtj_sweep.py` (closed-loop sweep).
Raw numbers: `docs/review/artifacts/mtj-pilot/*.csv`. All runs: refined2 net, 50 held-out starts,
`zoh`, control_dt 0.05, dt 0.01, CPU. Float refined2 on these 50 starts: median miss 644k km.
These are pilot numbers (2 chips, 50 flights), not paper numbers.

## What the model does

- The 4 weight matrices (33,920 weights) go on binary MTJ cells; the 387 biases stay digital.
- 8-bit signed weights with one scale per output column, bit-sliced (differential: 7 magnitude
  slices on a + and a - column; or offset-binary with a reference column).
- G_P = 1/R_P, G_AP = 1/(R_P (1+TMR)), log-normal device spread, Gaussian read noise per read.
- Rows read 32 at a time, DAC on the inputs, ADC on each column group, subtraction before or after the ADC.
- DAC and ADC ranges are calibrated once on an ideal copy of the chip at 25 C (99.9th percentile).
- Write errors are applied to stored cell states following gap E Part E (reset-then-write or
  overwrite, directional ratio, realised mean flip rate matched, log-normal per-cell spread).
- Temperature lowers TMR; the decoder keeps the 25 C step unless `--recalibrate 1`.
- Change from the spec: hidden-layer inputs are softplus outputs (never negative), so they use a
  unipolar DAC (all codes on the positive side). This halves the DAC error for free.
- Self-test (`--selftest`): an ideal chip matches the 8-bit fake-quantised float net
  (1-cos 5.4e-4) for both encodings and both state maps; write-error matching gives 1.07e-3 for a 1e-3 target.

## Main finding: the refined net does not survive 8-bit weights

| Setting (TMR 150%) | open-loop 1-cos vs float | median miss |
|---|---|---|
| Float net | 0 | 644k km |
| Ideal chip, 8-bit weights only | 5.4e-4 | **17.0M km** |
| 10-bit weights (fake-quant) | | 7.9M km |
| 12-bit weights | 1.2e-5 | 2.1M km |
| 14-bit weights | 1.3e-7 | 780k km |
| Float, 0.1% multiplicative weight noise | | 5.2M km |
| 8-bit + DAC 7 / 8 / 10 bits | 9.5e-2 / 4.5e-2 / 7.9e-3 | 66M / 35M / 20M km |
| 8-bit + device spread 1% / 2% / 5% | 3e-3 / 1e-2 / 5-9e-2 | 13-124M / 11-168M / 51-257M km |
| 8-bit + ADC 6 / 9 bits | 0.13 / 4e-3 | 116M / 15M km |
| Spec defaults (DAC 7, ADC 9, spread 5%, noise 1%), any TMR 50-200% | 0.1-0.6 | 28M-330M km |

- The 17M km for the ideal chip is checked: plain fake-quantisation of the float weights gives the same number, so it is not a bug in the crossbar code.
- The BC net also degrades (3.76M km float, 13.3M km at 8 bits), but it changes less, because it was never accurate to begin with.
- Strong RQ1 evidence: open-loop error of 5e-4 (looks perfect) gives a 26x worse miss.
- Chip-to-chip spread is large: with the same 1% spread, chip 0 misses by 13M km and chip 1 by 124M km.
- With every spec default on, TMR and ADC bits hardly matter yet, because the weight, DAC and spread errors already ruin the flight. An RQ2 TMR x ADC map on this net would be flat at "failed".

## What this means

The Neural-ODE refinement found a very sharp solution: about 14-bit weight precision is needed to keep its gain. Real MTJ hardware cannot give that. So before the RQ2-RQ4 sweeps mean anything, the likely next step is hardware-aware refinement: run the same Neural-ODE refinement with the quantised / noisy crossbar in the loop (straight-through estimator for rounding, fresh chip noise every step). That is also a natural paper result: "refined for the chip" vs "refined in float, then deployed". This needs mema's decision.

## Chip-aware refinement pilot (mema chose this option, 12 Dec)

Code: `code/gcnet/hw_refine.py`, `code/scripts/15_hw_refine.py`. Each training step draws a new chip and flies a batch through it, then back-propagates with straight-through gradients for the rounding.
- `--standin exact` (default): the forward pass is the full simulator of `mtj.py`.
- `--standin fast`: weights, DAC and spread only.

CPU pilots (4 threads, 64 flights per step, 64 validation flights, dt 0.05, Adam lr 1e-5, starting from refined2). They are short, so they show which flaws are easy to train around, not where training ends.

| Flaws in the loop | Before | After | Steps / time |
|---|---|---|---|
| 8-bit weights only (fast) | 17.1M km | **1.0M km** | 20 / 40 s |
| 8-bit + DAC 7 (fast) | 69M | 38M | 30 / 70 s |
| 8-bit + spread 5% (fast) | 158M | 107M, still falling | 40 / 93 s |
| 8-bit + DAC 7 + spread 5% (fast) | 155M | 103M, still falling | 60 / 125 s |
| 8-bit + ADC 9 + read noise 1% (exact) | 11.9M | 11.1M | 30 / 280 s |

Check on the full simulator, using the weights-only net (`hw_pilot_w_check.csv`):
- On the ideal 8-bit chip it misses by 1.24M km, against 17M km for refined2. So the fix transfers.
- With read noise 1% it misses by 10M km. With ADC 9 bits it misses by 43M km. The fast stand-in leaves both out, which is why `exact` is the default.

What this suggests:
- Weight rounding is easy to train around.
- Device spread of 5% is the hardest flaw. In a bit-sliced differential layout, every OFF (AP) cell still leaks current. At TMR 150% and 5% spread, that adds roughly 3-5 integer steps of random error to every weight, out of 127. The float net already fails at 0.1% weight noise.
- Read noise is fresh on every read, so training can only make the net tolerate it, not cancel it.
- The RQ2 answer may be a tolerance map: which spread and read-noise levels a chip-refined net can fly with. A single TMR × ADC grid at the spec defaults would be flat.
- Cheap mitigations worth adding as sweep options: averaging several reads (cuts read noise by √n), and a per-chip digital gain/offset calibration per column (aimed at the static spread).
