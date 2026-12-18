# Chip-in-the-loop evolution on calibrated chips (cloud, 13 Dec 2026)

mema's idea: use evolution on the chips that made it after per-chip calibration (`2026-12-13-noise-immunity.md`).

There were two questions:
1. Does gradient-free tuning on the real (simulated) chip beat the gradient calibration?
2. Does it remove the need for precise cell measurements? Its fitness uses only flight outcomes, never a cell measurement.

Budget: about 1 hour of cloud CPU (4 cores), as mema asked. Results are verified on fresh held-out starts with fresh read-noise draws. This is **preliminary**: 4 chips, one run each, a short evolution.

## Short answer

- **No verified gain.** CMA-ES improved its own fitness on the flights it was trained on: 0.249 → 0.182 and 0.204 → 0.172 (lower is better). But on 200 fresh held-out flights, arrival under 300k km did not improve and was slightly worse at 0.05% read noise. Chip 0 went 21% → 14% and chip 1 went 13% → 8%. That is overfitting to the 32 fitness flights and their noise draws.
- **It does not yet replace precise cell measurement.** The chip calibrated with 0.2% measurement error went 7.8M → 5.8M km. That is a 26% better median, so flight-only tuning does pull in the right direction, but still 0% arrive.
- **The landscape is extremely sharp.** Even with only the 8 output-layer knobs, a random relative change of 3e-5 (0.003%) already costs flights. So evolution needs tiny steps and many evaluations. The ~800 flights per chip used here are far too few.
- **Recommendation:** keep gradient per-chip calibration as the main route. If evolution is pursued for RQ5:
  - use at least 128 fitness flights per candidate;
  - use common read-noise draws across candidates;
  - keep a held-out check every few generations, accepting a step only if the held-out score also improves;
  - run it on the GPU, at about 10× the budget used here.

## Setup

- **Chips:** the same net as the noise-immunity note (`runs/cloud_margin/k1.10/thr_q8.pt`, T×1.10, ideal-chip ceiling 57%). 8-bit weights, TMR 150%, spread 1%, weights-only (no DAC/ADC). Each chip was calibrated per chip with `27_chip_finetune.py --save-chip`: 300 steps, lr 1e-5 → 1e-6, exact cell measurement unless stated. The re-runs reproduced the earlier calibration numbers exactly.
- **Knobs** (`scripts/29_chip_evolve.py --target out`): the 4 output-layer biases (3 direction + throttle) and 4 per-column digital gains. That is 8 knobs, all in the digital periphery, so nothing is re-programmed. The script also supports all 776 biases and gains (`--target all`). It was not run, because the step-size check showed it is even sharper.
- **CMA-ES:** σ0 = 2e-5 (from the calibration below), 12 generations × 8 candidates, plus the incumbent re-scored each generation.
- **Fitness:** 32 training-pool starts, resampled every 4 generations, flown on that exact chip with 0.05% read noise per read (about 100 averaged reads at the 0.5% spec), dt 0.05. Fitness is the mean of log10(miss / 300k km), clipped at −1. About 8.5 min per chip with 4 runs in parallel.
- **Verification:** 200 fresh held-out starts (eval set indices 100–299, never used by the calibration report or by the fitness), dt 0.01. The read noise is a fresh stream of draws. Each chip is flown at 0, 0.05% and 0.5% read noise.

**Step-size check** (an ideal chip, 8 output knobs, fitness 0.002 at the start; lower is better):

| Random step | 1e-5 | 3e-5 | 1e-4 | 3e-4 | 1e-3 |
|---|---|---|---|---|---|
| Mean fitness | 0.011 | 0.065 | 0.27 | 0.67 | 1.18 |

With all 776 knobs the same steps give 0.013, 0.149, 0.55, 1.03 and 1.56.

## Results (200 fresh held-out flights)

Each cell is median miss / % arriving under 300k / % under 710k. Zero rows (where every flight misses) are not repeated.

| Chip | Read noise | Calibrated (before) | + CMA-ES (after) |
|---|---|---|---|
| chip 0 | 0 | 376k / 32% / 88% | 382k / 31% / 86% |
| chip 0 | 0.05% | 614k / 21% / 58% | 552k / 14% / 63% |
| chip 1 | 0 | 335k / 34% / 100% | 335k / 31% / 100% |
| chip 1 | 0.05% | 485k / 13% / 75% | 534k / 8% / 76% |
| chip 2 | 0 | 608k / 0% / 64% | 614k / 0% / 60% |
| chip 2 | 0.05% | 664k / 0% / 55% | 711k / 0% / 50% |
| chip 0, calibrated with 0.2% measurement error | 0.05% | 7.79M / 0% / 0% | 5.78M / 0% / 0% |

At 0.5% read noise (one read), every chip misses by 4–16M km before and after, so 0% arrive.

Two side observations:
- The held-out numbers confirm the calibration result on a second, fresh set of starts: chip 0 32% and chip 1 34% at zero read noise (26% and 40% on the first set).
- Calibrating with 0.2% measurement error looked fine on its own model: the validation median was 307k km on the *measured* cells. But the real chip misses by 7.8M km. The gradient route trusts its measurements, so measurement precision is a hard requirement for it.

## Files

- `code/scripts/29_chip_evolve.py` (`--calibrate` for the step check; `--target out|all`).
- `code/scripts/27_chip_finetune.py` gained `--save-chip`.
- Results are in `docs/review/artifacts/2026-12-13-chip-evolve/`: per-chip summaries with fitness history and before/after, and `calib.csv`.
- The saved chips (`code/runs/cloud_evolve/*.pt`) stay local.
