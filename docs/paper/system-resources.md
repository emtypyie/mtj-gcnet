# Proposed MTJ guidance chip: resource table

Made by `code/scripts/37_system_diagram.py` (counts computed from the network and `MTJConfig`). Block-level only;
the circuit and PCB are future work. Energy per step is in `docs/review/2026-12-14-energy-cost.md`.

## Per layer

| Layer | Shape | Weights | MTJ cells (7 slices x 2) | Row groups (32 rows/read) | DAC inputs | ADC conversions per read | Cells under write-verify (top 2 slices) |
|---|---|---|---|---|---|---|---|
| L1 | 6 x 128 | 768 | 10,752 | 1 | 6 | 896 | 3,072 |
| L2 | 128 x 128 | 16,384 | 229,376 | 4 | 128 | 3,584 | 65,536 |
| L3 | 128 x 128 | 16,384 | 229,376 | 4 | 128 | 3,584 | 65,536 |
| L4 | 128 x 4 | 512 | 7,168 | 4 | 128 | 112 | 2,048 |
| **Total** | | **34,048** | **476,672** | | **390** | **8,176** | **136,192** |

## Per guidance step and per mission

| Item | Value | Note |
|---|---|---|
| Guidance rate | one inference every 2.9 days | control step 0.05 TU; about 740 steps for the T x 1.10 transfer |
| DAC | 14-bit, 390 conversions per inference | held during repeated reads; 12-bit drops arrival to ~62% |
| ADC | 12-bit, 8,176 conversions per read | costs ~6 points vs ideal (90.8% vs 97.75%, 20 chips) |
| Read averaging | 100-400 reads per inference | 0.82-3.27 M ADC conversions per inference; 0.5% read noise -> 0.05-0.025% |
| Energy per inference | ~0.3-13 mJ | ADC-dominated; ~50 nW average at one step per 2.9 days |
| Temperature sensor + gain | 1 sensor, 4 digital gains | corrects +-2.5 C inside a band (0% without it) |
| Calibration bands | 25 bands of 5 C over 0-125 C | ~33 kB per band (8-bit weights), ~831 kB total; or hold one band with a heater |
| Band switch | re-write up to 476,672 cells | write-verify on the top 2 slices (136,192 cells); WER 1e-5 unprotected = 65% |

## One-time ground calibration per chip

| Step | Work | Our simulation cost |
|---|---|---|
| Measure cells | 476,672 conductances to ~0.02% | 0.02% measurement error costs ~1 point |
| Fine-tune | 300 straight-through-estimator steps against the measured chip | ~11 min on 4 CPU threads (exact simulator) |
| Re-program | up to 476,672 writes, top 2 slices write-verified | per band if bands are used |

## What each block buys (0.5% spread, verified)

| Block | Without | With |
|---|---|---|
| Per-chip calibration | 4% arrive (20 chips) | 97.75% (CI 94.7-99.7) |
| Read averaging (0.5% noise) | 1 read: 0% | 100 reads 81.7%, 400 reads 95.9% |
| 14-bit DAC (vs 12-bit) | 62.5% (4 chips) | 90.8% (20 chips, with 12-bit ADC) |
| Temperature gain fix (+-2.5 C) | 0% | 91.6-94.9% (18 chips, 0.025% noise) |
| Top-slice write-verify (WER 1e-5) | 65% | 84% |

Caveat: hot operation is weaker. At a 100 C band with 0.025% read noise only 2 of 4 chips work (mean 41%).
