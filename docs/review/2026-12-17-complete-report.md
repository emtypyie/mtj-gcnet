# Complete report, 17 Dec 2026 (12:40 IST)

Study: closed-loop evaluation of a neural spacecraft guidance network (ESA G&CNET-style MLP, 6 -> 128x3 -> 4, Earth-Mars-type transfer) running on a simulated, non-ideal MTJ crossbar chip. Success = final miss < 300,000 km. A chip is scored by the % of 100 held-out flights that arrive. Error bars are 95% bootstrap CIs over chips. Every number below was checked against the CSVs in `docs/review/artifacts/margin-chip-aware/` (figure: `docs/paper/figures/seed-comparison.png`, script 43).

## 1. Baseline and task

- Task with 10% time margin (fly 1.10 T, expert time-optimal at 0.883 of the real thrust). Float net: median miss 6.1k km, 100% arrive. 8-bit chip-aware net on an ideal chip: 137k km, 100% arrive.
- Three training seeds of the 8-bit chip-aware net (same warm start; BC split, shuffle and refine batches differ). Seed 1 on an ideal chip: 100% arrive (median 112k km).

## 2. Main results

Uncalibrated chips: with 0.5% cell-to-cell spread almost every chip fails (seed 0, 20 chips: 4% arriving on average; across all 468 uncalibrated chip evaluations only 16 are above 0%, max 84%). The uncalibrated spread limit is about 0.02-0.05%.

Per-chip calibration at 0.5% spread (ideal DAC/ADC), % arriving:

| Seed | no read noise | 0.025% read noise | 0.05% read noise |
|---|---|---|---|
| 0 | 95.3 [90.1, 99.0] (30 chips) | 91.5 [84.0, 96.9] (18) | 78.7 [74.0, 82.9] (22) |
| 1 | 100.0 [99.9, 100] (32) | 99.4 [98.6, 99.9] (28) | 94.1 [91.5, 96.3] (32) |
| 2 | 96.8 [90.6, 100] (32) | 96.3 [90.3, 99.7] (32) | 90.8 [84.7, 95.3] (32) |

Realistic converters (14-bit DAC, 12-bit ADC) after calibration:

| Seed | no read noise | 0.05% read noise |
|---|---|---|
| 0 | 90.8 [88.4, 93.2] (20) | 71.3 [67.6, 75.1] (16) |
| 1 | 97.6 [95.1, 99.3] (19) | 86.4 [80.8, 91.1] (19) |
| 2 | 95.4 [93.0, 97.4] (22) | 74.8 [67.2, 82.0] (22) |

Converter map, seed 1, 4 chips (no noise / 0.05% noise): DAC 13 + ADC 12: 93.8 / 85.8%. DAC 12 + ADC 12: 79.0 / 66.8%. DAC 14 + ADC 10: 67.7 / 51.3%. Earlier (seed 0): DAC 10 = 9%. So the ADC must stay at 12 bits; the DAC can drop to 13 bits at small cost.

Read averaging, seed 1, 2 chips (1 / 4 / 16 averaged reads): 0.1% read noise 86.5 / 97.5 / 99.5%; 0.2% read noise 50.5 / 81 / 98%. Guidance runs every ~2.9 days, so averaging is free in time.

Temperature (calibrate at 50 C, fly at 47.5 / 50 / 52.5 C with temperature sensor + per-layer gain fix, 0.025% read noise):

| Seed | 47.5 C | 50 C | 52.5 C |
|---|---|---|---|
| 0 (20 chips) | 91.1 [86.8, 94.9] | 95.3 [93.1, 97.3] | 95.3 [92.2, 97.8] |
| 1 (16 chips) | 94.5 [88.5, 98.6] | 98.6 [96.9, 99.7] | 90.8 [82.7, 97.3] |
| 2 (16 chips) | 90.8 [80.4, 98.3] | 96.3 [91.1, 99.3] | 96.1 [91.1, 99.8] |

Without the correction, +/-2.5 C gives 0%. A 100 C band with 0.01% read noise (10 chips): 73.3% at 100 C, but chip-dependent (7 chips 85-100%, chips 65 and 67 at 0-9%, chip 70 48%).

Larger spread: 1% spread after calibration, 16 chips: 44.0% [23.0, 65.8]; only 4 of 16 chips reach 95%.

Earlier research questions: RQ1, open-loop error ranks hardware setups (Spearman 0.89 across configs) but says almost nothing per flight (about 0). RQ3, write errors: protecting the top 2 bit-slices with write-verify gives 94% of perfect protection (WER 1e-5: 65% -> 84% arriving); error direction (P->AP vs AP->P) was not significant.

## 3. The recipe that works (0.5% spread chip)

Time margin task + 8-bit chip-aware training + top-2-slice write-verify + per-chip calibration against measured cells + read noise at or below 0.05% per read (or about 16 averaged reads at 0.2%) + DAC 13-14 bits with ADC 12 bits + a calibration band every ~5 C with a temperature sensor and gain fix.

## 4. Limits and failures (to report honestly)

- Seed variation is large: at 0.05% noise seed 0 is 79% vs 91-94% for seeds 1 and 2; on the same six chips (20-25) seed 0 is 81% vs 96-97%. The paper must report all three seeds, not the best one.
- Calibration is not guaranteed: seed-2 chip 32 stayed at 0% after calibration; seed-0 chip 14 reached only 37%.
- 1% spread is a coin flip per chip (44%). 100 C is chip-dependent.
- Converter loss plus read noise compounds (seed 0: 71%).
- The nominal transfer time (5.39 yr) differs from the paper (4.62 yr) and must be disclosed; the 300k km threshold needs a justification sentence.
- All results are simulation only; no hardware.

## 5. Machine status

- Jane: day queue (26 chips) and evening queue (39 chips) finished, last push 02:37 IST. Two out-of-memory chips this morning were redone. Idle now.
- Codespace: 8 chips finished 00:02 IST. Idle.
- Laptop: 49 of its 50 queued chips pushed (last 06:27 IST). Missing: seed-1 DAC14 chip 49 (no push since; the laptop is probably off). Rerun it with the same queue line; done chips are skipped.
- The old "MTJ margin push" scheduled task on the laptop is disabled (not deleted; mema can delete it by hand).

## 6. Paper draft

- `docs/paper/draft.md` is still v0.6 (13 Dec). It does not yet contain the calibration, converter, temperature, read-averaging or three-seed results. The Google Doc copy is v0.6 too.
- Figures ready: system diagram, closed-loop diagram, results overview, line charts, trajectory top view, seed comparison (`docs/paper/figures/`, scripts 37-43).
- Open placeholder: whether RQ1 and RQ3 are re-run on the margin task.

## 7. Suggested next steps

1. Update the draft to v0.7 with sections 2-4 above (results with CIs, recipe, limits), and the seed comparison figure.
2. One more seed (seed 3) on ~16 chips, to show whether seed 0 or seeds 1-2 are typical.
3. Investigate the two non-rescued chips (seed-2 chip 32, seed-0 chip 14): longer calibration or a different learning rate.
4. Converter map and read averaging on more chips (now 4 and 2).
5. Rerun laptop chip 49.
