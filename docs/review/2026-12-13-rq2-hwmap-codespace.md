# RQ2 hardware map for the T×1.10 margin net, no device spread (codespace, 13 Dec 2026)

Codespace run. Ran on a
2-core GitHub Codespace, no GPU, CPU torch 2.15, `--threads 2`. Scoring is the frozen gate: a flight
arrives if its final miss is **< 300,000 km**; a chip is scored by the % of its flights that arrive.

## What was run

Net: `checkpoints/gcnet_m110_hw_w8.pt` (T×1.10, g = 0.882939; an STE net, judged only on the chip
simulator). Data: `18_margin_data.py --k 1.10 --n-train 1500 --n-eval 1000 --workers 2 --out-run
big_m110` (~9 min; nominals fell back to the committed `2026-12-13-margin-nominals.json`).
Sanity check (1 chip, 8-bit, ideal DAC/ADC, no spread/noise): **chip median 1.369e5 km**, matching
the expected ~1.37e5.

Map (`14_mtj_sweep.py`): weight bits fixed at **8**; **ADC ∈ {6,8,10,12,none}**, **DAC ∈
{6,8,10,none}**, **rows ∈ {32,128}**, read noise ∈ {0, 0.005}, device spread 0, 3 chips × 100
flights → 80 combos, 240 chip rows, **~85 min** (resumable). `none` = ideal (infinite-bit) converter.

## Results

**Read noise 0 (spread 0).** The only combinations that keep flights arriving at ≥95% are the
**ideal converters**. Every finite ADC/DAC pair except ADC 12 + ideal DAC is 0%.

| ADC | DAC | rows | % arrived (3 chips) | median miss |
|---|---|---|---|---|
| none | none | 32 | **100 / 100 / 100** | 137k km |
| none | none | 128 | **100 / 100 / 100** | 136k km |
| 12 | none | 32 | 5 / 5 / 5 | 698k km |
| 12 | none | 128 | 2 / 2 / 2 | 857k km |
| 10 | none | 32 | 0 | 3.64M km |
| 12 | 10 | 32 | 0 | 5.53M km |
| none | 10 | 32 | 0 | 5.98M km |
| 8 | none | 32 | 0 | 13.3M km |

- **DAC bits are the hard wall:** any finite DAC (6/8/10) gives 0% even with a 12-bit ADC.
- **ADC bits alone are not enough:** the best finite-ADC arm (12-bit ADC, ideal DAC, rows 32) reaches
  only 5% (698k km median). So on this margin net the deployable configuration is the **all-digital
  path (ideal converters)**; there is no cheaper mixed-signal setting that holds 95%.
- `rows` (32 vs 128) barely matters once a combo is near the threshold (698k vs 857k); at 128 rows
  the drop from 100% only sets in for the finite arms.

**Read noise 0.5% (spread 0).** **No combination passes**, including ideal converters: the ideal
ADC/DAC arm drops from 100% to **0%** (median ~6.1M km). So 0.5% read noise alone, even with perfect
DAC/ADC and zero device spread, fails every flight; it must be removed by averaging or calibration
before bit-widths are the binding factor.

## RQ1 check (open-loop vs closed-loop across hardware settings)

Spearman between `ol_err_vs_expert_mean` and the per-chip `pos_km_median`, across all 240 chip rows:
**rho = 0.891** (n = 240; vs `pos_km_mean` rho = 0.896). Per read-noise: rho = 0.886 (noise 0),
rho = 0.899 (noise 0.5%).

This is a **different question from the earlier per-flight RQ1** (rho ~0 across flights on one
ideal net). Here the variation is driven by hardware settings, and open-loop error tracks the final
miss strongly: open-loop error is a good predictor of *which hardware configuration* flies, but not
of *which flight* fails on a fixed net. State both when citing RQ1.

## Caveats

- Weight bits were fixed at 8 by the run command; this maps ADC/DAC/rows, not weight precision.
- 3 chips per combo, deterministic at read noise 0 (device spread 0), so the three chips coincide
  there; the read-noise rows vary a little by chip.
- The `float` row (chip = -1) is the STE latent float net (~4.7e7 km) and is not usable; judge the
  chip rows only.
- The read-noise arm is the harsher `MTJConfig` default (0.5%); the cloud session found even 0.1%
  spread breaks the margin net without calibration, consistent with this.

## Files

- `docs/review/artifacts/margin-chip-aware/cs_m110_hwmap.csv` — full CSV (242 rows: header + 1 float
  + 240 chip rows). Columns: `ol_err_vs_expert_mean`, `ol_err_vs_expert_median`, `pos_km_*`,
  `vel_ms_*`, `pct_arrived`.
- Run dir (git-ignored): `code/runs/big_m110/mtj_sweep/cs_m110_hwmap.{csv,json}`, log
  `code/runs/cs_run/cs_m110_hwmap.log`.
