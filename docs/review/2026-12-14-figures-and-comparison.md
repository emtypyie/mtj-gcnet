# Figures for 14 Dec results, with a comparison to other papers

Made by `code/scripts/36_comparison_figures.py`. Our numbers are read from the CSVs in `docs/review/artifacts/margin-chip-aware/`. The literature values are copied from our literature maps (`docs/mtj-crossbar-lit-map-01..08.md`) and the gap E notes. Those links were verified when the maps were written. Every number is the value the paper used or reported; none was re-derived here.

## 1. Calibration on 20 chips (`figures/2026-12-14-calibration-20chips.png`)
Each dot is one simulated chip at 0.5% cell spread, flown 100 times from fresh starts.
- Before calibration: 4% of flights arrive.
- After measuring every cell and fine-tuning the net to that chip: 97.8% arrive (95% CI 94.7-99.7). 17 of 20 chips are above 95%.
- Read noise has to be averaged down:
  - 0.025% per inference (about 400 reads at 0.5%) gives 95.9%.
  - 0.05% (about 100 reads) gives 81.7%.
- The orange rings are the laptop's real 100-read runs. They sit inside the 0.05% cloud, so the "noise / sqrt(reads)" shortcut holds.

## 2. What we need vs what papers assume (`figures/2026-12-14-vs-literature.png`)
- **Spread.**
  - Other MTJ papers assume or measure 4-10% cell spread: Hirtzlin 2019, Roy/Patil/Shanbhag 2022, STRIDe 2026 and Chen 2023 at 4-5%; the Liu 2025 wafer measured 9.4-10.2%.
  - Our closed-loop net, uncalibrated, already breaks at 0.05%, which is about 100x tighter than real devices.
  - With per-chip calibration it works at 0.5% and half-works at 1%. That still sits below what devices give today.
- **Read noise.**
  - Rudge 2025 used the same ESA G&CNET with 1% (RRAM) and 2% (PCM) read noise, but judged it open-loop only.
  - Closed loop we need about 0.05% or less per inference. That is 20-40x lower, and it needs averaged reads.
- **Converters.**
  - Typical setups use 3-9 bits: STRIDe 3-4, Roy 6+, AIHWKit 8, and Rudge 7-bit DAC with 9-bit ADC.
  - We need a 13-14 bit DAC; a 12-bit ADC is nearly free. The input DAC, not the ADC, is the wall.
- **Write errors.**
  - Raw STT writes at 10 ns fail 3e-3 to 9e-2 of the time (Ray).
  - With an assist field and 5 ns pulses: 1e-5 (Ray). Arrays have reached a 1e-6 floor (Hu 2019). Design targets are 1e-6 to 1.5e-7.
  - We are fine at 1e-6 and borderline at 1e-5 (65%, 84% with top-slice write-verify).
  - BNN classifiers tolerate 1e-3 (Hirtzlin 2019). Guidance is about 100x stricter than classification.

Plain reading: on every axis, closed-loop guidance needs a much cleaner chip than the classification and open-loop papers assume. Calibration, averaging and a precise DAC close most of that gap, but not for free.

## 3. The recipe ladder (`figures/2026-12-14-recipe-ladder.png`)
Starting from a 0.5%-spread chip, the bars add one fix at a time:
- calibration: 4% -> 98%;
- read noise: 1 read 0%, 16 reads 42%, about 100 reads 82%, about 400 reads 96%;
- DAC 10 / 12 / 14 bits: 9% / 62% / 94%;
- temperature, 2.5 C off the calibration point with no correction: 0%;
- calibrating per 5 C band plus a sensor gain fix: 92% at the band centre and 83% / 92% at 2.5 C below / above.

## Caveats
- Single net (seed 0); second seed queued (E-L1).
- The converter and temperature rows use 4-6 chips each.
- Literature values come from different devices and tasks. Read them as the operating points those papers assume, not as a head-to-head.
- Ray's paper year is unclear in our map.
