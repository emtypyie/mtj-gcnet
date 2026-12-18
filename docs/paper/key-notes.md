# Key notes for the paper (every finding so far)

Last updated 13 Dec 2026. These are short notes so nothing gets forgotten when we write. Each one has its number, where it came from, and how sure we are.

**Status tags**
- **[verified]**: many flights, checked or repeated.
- **[pilot]**: one seed or a few chips. Don't quote it as final.
- **[pending]**: still running.
- **[retracted]**: we said it once, and it turned out wrong.

Unless a note says otherwise, the net is `gcnet_big_refined2.pt`. Flights use `zoh` with control every 2.9 days, dt 0.01, on the shared held-out starts.

---

## Title (chosen by mema, 13 Dec)

- **Closed-Loop Evaluation of Neural Spacecraft Guidance on Non-Ideal MTJ Crossbar Hardware**

## Setup we must state clearly

- **Success rule (frozen 13 Dec by mema).** A flight succeeds if its final position miss is under **300,000 km**. Each chip is scored by the **% of its flights that arrive**, with the median miss as a backup. We never use p95 as pass/fail. Velocity is reported but not used. [verified]
  - Why 300k: the float net gets 88-89% of flights under it, so it's a target the ideal net can actually hit.
  - Why not p95: the earlier proposal of 710k km (2 × the float net's p95) was larger than even a clean chip's own p95 (771k km), so a p95 test would mark every perfect chip as failed.
  - Source: `docs/review/2026-12-12-tolerance-open-item.md`.
- **Task: 10% time margin (frozen 13 Dec).** We fly to T × 1.10. The expert is time-optimal for a slightly weaker engine (g = 0.8829), so the real spacecraft has a 12% thrust margin. We added this because the time-optimal transfer has zero spare thrust to fix errors. [verified as a decision]
  - Source: `gcnet/margin.py`, `docs/review/2026-12-13-robustness-pilots.md`.
- **Nominal transfer time: 5.39 yr in our solver vs 4.62 yr in Origer & Izzo (arXiv 2404.16908). Disclose this.**
  - We checked the constants, the dynamics and the start state (they also match the source paper's Kepler elements, arXiv 2203.15490).
  - A 200k-sample global scan found only the 5.392 yr solution.
  - 4.62 yr would need Γ ≈ 0.11 mm/s².
  - So our numbers can't be compared one-to-one with theirs. [verified]
  - Source: `docs/review/2026-12-12-nominal-tof-check.md`, `scripts/17_check_nominal_tof.py`.
- **We fly `zoh` (zero-order hold, 2.9 days), not their continuous control.** The refined nets are specialised to `zoh`: refined2 misses by 586k km with `zoh` and by 1.06M km with continuous control. A chip would run in `zoh`. Say this. [verified]

## The float net (the baseline everything is measured against)

- **More data plus extra samples near the end of each trajectory was the biggest lever.**
  - Going from 20k to 100k trajectories, with 50 extra samples in the last 5% of each, cut the median miss from 582k to **134.5k km** (p95 354k, 13 m/s) on 500 held-out starts. That is 4.3× better.
  - On the paper's single nominal trajectory it misses by 24k km and 2.1 m/s. [verified]
  - Source: `docs/review/2026-12-12-big-run.md`, commit b4a3037.
- **The training pipeline is BC, then Neural-ODE refinement, then an Adam polish at fine dt** (following 2404.16908).
  - BC alone: 1.55M km.
  - Refined: 138k km.
  - Polished: 134.5k km. [verified]
- **Evolution on the float net (CMA-ES / ES) gave no gain.** It was underpowered, so we call it inconclusive, not negative. [pilot]

## RQ1: open-loop accuracy is not mission success

- **Per-flight open-loop error does not predict closed-loop miss.**
  - Spearman correlation: 0.11 / 0.14 for the BC nets, 0.004 for refined, 0.02 for refined2, −0.02 (p = 0.70) for big refined2. [verified]
- **A chip that looks almost perfect open-loop can fail completely closed-loop.**
  - Refined2 on an ideal 8-bit chip: open-loop error 5.4e-4 (1 − cos), but the median miss goes 644k → 17M km (26× worse).
  - Big refined2: 101k → 72M km.
  - Plain 8-bit rounding of the float weights gives the same numbers, so it's not a bug in the simulator. [verified]
  - Source: `docs/review/2026-12-12-mtj-layer-pilot.md`, commit 1fe059c.
- **Two chips with nearly the same open-loop error can differ 10× in miss** (e.g. 12M vs 130M km at 1% spread). [verified, small n]

## RQ2: what the hardware needs (the precision wall)

- **The net needs about 14-bit weights.** On an ideal chip, big refined2 misses by 72M km at 8 bits, 5.6M at 12 bits and 543k at 14 bits. Even 0.1% random weight noise sends the float net to 5M km. [verified]
- **14-bit ceiling.** A perfectly clean 14-bit chip, with no spread, no noise and no write errors, gets only **11-14% of flights under 300k** (median 524-534k km). The float net gets 88-89%. So rounding alone sets the ceiling before any device flaw. [verified, 100-200 flights]
- **With the spec's default flaws, everything fails.** At DAC 7, ADC 9, 5% spread and 1% read noise, the miss is 28M-330M km at every TMR from 50% to 200%. At these defaults TMR barely matters, because the other errors already dominate. [verified]
- **The cost of each flaw on its own** (old net, ideal chip plus one flaw):
  - DAC 7/8/10 bits: 66M / 35M / 20M km;
  - spread 1% / 2% / 5%: up to 124M / 168M / 257M km;
  - ADC 6/9 bits: 116M / 15M km. [verified]
- **Cheap hardware fixes, ranked** (gain for the cost):
  1. chip-aware training, the biggest win;
  2. ADC 9 → 12 bits, about 10×;
  3. a separate ADC range for each physical column, about 2.4× for almost nothing;
  4. DAC 7 → 10 bits, about 2.3×;
  5. lower spread, 1.3-2×.
  [pilot] Source: `docs/review/2026-12-12-mtj-mitigations.md`, commit 7e59595.
- **Fixes that did not help (report them as negative results):**
  - keeping the first or last layer digital;
  - averaging reads (when there is no calibration);
  - a reference column instead of differential pairs, which was worse;
  - 2-4 MTJs per weight (3-5 bit weights), which was much worse. [pilot]
- **Layer 2 (the second 128×128 hidden layer) is the most precision-hungry layer**, but mixed precision there doesn't save the chip:
  - 2 cells per bit (+48% cells) cuts the miss about 3×;
  - 4 cells per bit, or a digital layer 2, adds nothing;
  - 0% of flights arrive in every case, because all four layers carry random error. [pilot] Source: `docs/review/2026-12-13-noise-immunity.md`.

## Chip-aware training

- **Training with 8-bit rounding in the loop works for the rounding.** Big refined2 on an ideal 8-bit chip went from 72M to **1.37M km** (win-4050, 3 chips × 100 flights). But that's still about 0% of flights under 300k. [verified]
  - Source: `docs/review/2026-12-13-mtj-hw-refine-overnight.md`.
- **Training with DAC/ADC/spread in the loop has not converged yet.** It reached 7M km with no spread, and 32-44M km with 1-2% spread. [pilot, re-running on the margin task]
- **Chip-aware nets only work as quantised weights.** Their latent float weights fly badly (63-66M km), so always judge them on the chip simulator. [verified]
- **They are tuned to their exact rounding.** 0.1-0.25 LSB of random error, or giving a layer *more* bits, breaks them. [pilot]

## Time margin

- **With chip-aware 8-bit training, T × 1.10 gets 280k km and 99% of flights under 710k on an ideal 8-bit chip.** T × 1.00 got 682k (52%) and T × 1.05 got 529k (64%).
  - Re-scored at 300k, the small-data margin net gets **57% arriving at a 276k median**.
  - A no-throttle version gave 263k, so the throttle isn't the reason. [pilot, one seed, small data]
  - Source: `docs/review/2026-12-13-robustness-pilots.md`, commit aebe280.
- **The margin does not help against random error.** Every arm falls to 0-5% at 0.1 LSB of random error. [pilot]
- **With plain float refinement, the margin nets never learned to use their spare thrust** (the throttle stayed within ±0.3% of g). [pilot]
- **Seed repeats at 300k (codespace, seeds 1-3, small data with 6k trajectories per arm, chip-aware 8-bit, ideal 8-bit chip, scored as 8-bit per-column weights):**
  - **T × 1.10:** 31.4%, 40.4% and 55.0% of flights arrive (**42.3 ± 9.7%**, median 345k km).
  - **T × 1.00:** 12.0%, 0% and 0% (**4.0 ± 5.7%**, median 887k km).
  - These are the `q8` rows (500 flights per seed). The `chip_ideal8` rows (100 flights, full simulator) say the same thing; we quote only the `q8` numbers, so there is one figure (mema, 13 Dec).
  - So the margin gives about **10× more arrivals**, and it's better on every seed.
  - Both arms get 0% on the realistic chip.
  - The small-data nets reach only about 42%, while the full-data margin net (below) reaches 100%. So data size matters as much as the margin. [verified, 3 seeds] Source: `docs/review/2026-12-13-margin-seeds.md`, commit 76c6b72.
- **Full-data margin net (win-4050, 100k margin trajectories; T × 1.10):**
  - **Float:** median **6,117 km**, p95 16k km, 1.3 m/s, **100%** of 500 held-out flights arrive. That's 22× better than the T × 1.00 float net (134.5k km), so the margin also makes the *float* problem much easier.
  - **8-bit chip-aware net, ideal 8-bit chip** (full simulator, no DAC/ADC/spread/noise): median **136.8k km**, p95 167k, **100% arrive** (5 chips × 100 flights, deterministic).
  - **The spread wall** (same net, ideal DAC/ADC): spread 0.5% gives 16% arriving (chips: 0, 78, 0, 0, 2%); spread 1% and 2% give 0%. DAC 10 / ADC 12 + 0.5% read noise + 1% spread: 6-68M km, 0%.
  - **Spread-trained exact stand-in:** plateaued at about 47M km (negative, matches the overnight run).
  - [verified against the pushed CSVs, commit 46eb830: 5/5 chips at 136,764 km and 100%; spread 0.5% gives 78% on chip 1, 2% on chip 4 and 0% on the rest; 1% and 2% give 0% on all chips. Not re-flown on the cloud, because the margin eval data lives only on win-4050] Source: `docs/review/2026-12-13-margin-chip-aware.md`, `docs/review/artifacts/margin-chip-aware/`, checkpoint `gcnet_m110_hw_w8.pt`.
  - **Second training seed (seed 1, laptop E-L1, 15 Dec 00:05 IST; same warm start, different BC split/shuffle/refine batches):** float margin net median 12.7k km, 100% arrive (seed 0: 6.1k). 8-bit chip-aware net on the ideal chip (10 chips x 100 flights): **100% arrive, median 112k km** (seed 0: 100%, 136.8k). At 0.5% spread uncalibrated: 0% (median 14.9M km), the same spread wall as seed 0. So the main uncalibrated results replicate on a second seed; seed-1 calibration runs are queued. [verified, `rq_m110_s1_ideal_sigma.csv`, `checkpoints/gcnet_m110_hw_w8_s1.pt`]
  - **Seed-1 net calibrated at 0.5% spread (laptop E-L3, chips 0-3, 15 Dec 07:24):** before 0% on all; after: read noise 0 -> **100 / 100 / 100 / 100%** (median 84k km); 0.05% read noise -> **100 / 100 / 96 / 100%** (median 114k km). Seed 0 on the same chips: 96 / 100 / 99 / 100% at noise 0, and 67 / 96 / 92 / 87% at the same effective noise (0.5% x 100 reads). So calibration replicates on seed 1, and seed 1 tolerates read noise better (4 chips only; more seed-1 chips queued). [verified, `rq_m110_s1_chipfine_005.csv`]
  - **20-chip headline (14 Dec, pooled jane 4-7 + laptop 0-3 + codespace 8-11 + cloud 20-27, 0.5% spread, 100 fresh held-out starts per chip):** after calibration, read noise 0: **97.75% arriving (95% bootstrap CI 94.7-99.7%), 17 of 20 chips >= 95%**, vs 4.0% before calibration. Effective read noise 0.025% (cloud, 8 chips): 95.9% (CI 90.1-99.6). Effective read noise 0.05% (codespace + cloud, 12 chips): 81.7% (CI 77.5-85.8). One cloud chip (22) is a hard case: 72 / 77 / 69%. [verified, `rq_m110_chipfine_005_cloud20.csv` + the jane/laptop/codespace CSVs]
  - **Per-chip calibration with 100 real reads (win-4050, chips 0-3, spread 0.5%):** read noise 0: 96 / 100 / 99 / 100% arriving. 0.5% read noise: 1 read 0% everywhere; 16 reads 23 / 52 / 64 / 28% (mean 42%); **100 reads 67 / 96 / 92 / 87% (mean 85.5%)**, medians 102k-252k km. [verified against `rq_m110_chipfine_005.csv`]
  - **Read-noise tolerance after calibration (codespace, chips 8-11, 0.5% spread, single read at lower noise):** noise 0: 98.8%; 0.05%: 82%; 0.1%: 45%; 0.2%: 12%. Effective noise 0.05% = 0.5% averaged over 100 reads, and it matches the laptop's real 100-read 85.5%; jane's real 64 reads also matched the shortcut. So a calibrated chip needs per-inference noise <= ~0.05%. [verified, `rq_m110_chipfine_005_cs.csv`]
  - **0.2% spread, real 64 reads at 0.5% noise (jane):** after calibration 80 / 64 / 76 / 64% (mean 71%), from 0-4% before. [verified, `rq_m110_chipfine_002_r64_jane.csv`]
  - **Calibration does not clear the converter wall (jane J2):** 0.5% spread with DAC 10 / ADC 12 in the loop: 0% -> 24 / 8 / 4 / 1% (mean 9%), medians 0.63-1.26M km. Better than uncalibrated, but finite converters still block it; DAC 12 running. [verified, `rq_m110_chipfine_005_d10a12_jane.csv`]
  - **DAC 12 / ADC 12 + calibration (jane J3):** 86 / 67 / 39 / 58% (mean 62.5%), up from 9% at DAC 10. So 2 more DAC bits matter more than calibration for the converter wall. [verified, `rq_m110_chipfine_005_d12a12_jane.csv`]
  - **Ideal DAC + ADC 12 + calibration (jane J4):** 97 / 99 / 78 / 99% (mean 93.3%). So after calibration a 12-bit ADC costs little, and the DAC is the converter wall. [verified, `rq_m110_chipfine_005_dnone_a12_jane.csv`]
  - **DAC 12 + ideal ADC + calibration (jane J5):** 82 / 72 / 52 / 66% (mean 68.0%). Converter 2x2 after calibration at 0.5% spread: ideal/ideal 98%, ideal DAC + ADC 12 93%, DAC 12 + ADC 12 62.5%, DAC 10 + ADC 12 9%. The DAC is the wall; ADC 12 is cheap. [verified, `rq_m110_chipfine_005_d12anone_jane.csv`]
  - **DAC 14 / ADC 12 + calibration (jane J6):** 96 / 97 / 87 / 94% (mean 93.5%), the same as ideal DAC + ADC 12. So the DAC needs 13-14 bits; 12 is not enough. [verified, `rq_m110_chipfine_005_d14a12_jane.csv`]
  - **DAC 14 / ADC 12 + calibration, 20 chips (15 Dec ~01:30, adds laptop E-L2 chips 30-35: 97/90/85/81/90/89% at rn 0, 84/72/71/60/72/68% at 0.05%):** read noise 0: **90.8% arriving (95% CI 88.3-93.2)**, 7 of 20 chips >= 95% (ideal converters: 97.75%, CI 94.7-99.7). 0.05% read noise (16 chips): **71.3% (CI 67.6-75.2)** vs 81.7% with ideal converters. [verified, jane/jane2/jane3 + `rq_m110_chipfine_005_d14a12_laptop_c30..35.csv`]
  - **DAC 14 / ADC 12 + calibration, 14 chips (adds jane E-J3 chips 56-59: 96/91/82/96% at rn 0, 67/74/73/68% at 0.05%):** read noise 0: **91.7% (CI 88.7-94.6)**, 6 of 14 chips >= 95%; 0.05% read noise (10 chips): 71.3% (CI 66.6-76.5). [verified, + `rq_m110_chipfine_005_d14a12_jane3.csv`; laptop chips 30-35 pending]
  - **DAC 14 / ADC 12 + calibration, 10 chips (14 Dec, jane E-J1 chips 36-41 + J6 chips 4-7):** read noise 0: **91.9% arriving (95% bootstrap CI 88.5-95.3)**, 4 of 10 chips >= 95% (ideal converters: 97.75%, 20 chips). With 0.05% read noise (chips 36-41): 71.8% (CI 64.3-80.3), vs 81.7% with ideal converters. So a 14-bit DAC costs ~6 points and stacks with read noise. [verified, `rq_m110_chipfine_005_d14a12_jane.csv` + `rq_m110_chipfine_005_d14a12_jane2.csv`]
  - **Calibration with 0.02% cell-measurement error (laptop L2, chips 0-2; chip 3 stopped at the 08:30 safety stop):** read noise 0: 94 / 100 / 99% (perfect measurement on the same chips: 96 / 100 / 99%). 0.5% read noise x 64 reads: 54 / 88 / 90% (mean 77%). So 0.02% measurement error costs ~1 point. [verified, 3 chips, `rq_m110_chipfine_005_meas02.csv`]
  - **DAC 12 / ADC 12 at 0.2% spread (jane J7):** 72 / 71 / 59 / 79% (mean 70.3%), close to 62.5% at 0.5% spread, so the converter loss barely depends on spread. [verified, `rq_m110_chipfine_002_d12a12_jane.csv`]
  - **Calibration at 1% spread is chip-dependent (8 chips).** No read noise: jane chips 4-7 100 / 31 / 0 / 100%, laptop chips 0-3 0 / 99 / 99 / 0% -> mean 54%, 4 of 8 chips >= 95%. With averaged reads at 0.5% noise: laptop 100 reads 0 / 90 / 81 / 5%; jane 64 reads mean 48%. So about half of 1%-spread chips become usable after calibration; the rest stay far off (0.36-0.52M km). [verified, `rq_m110_chipfine_010.csv`, `rq_m110_chipfine_010_jane.csv`]
  - **Seed-1 net, calibration at 0.5% spread, 12 chips (15 Dec; chips 0-3, 12-13, 20-25). Update 22:20 IST, codespace chips 14-15 added (14 chips): no noise 99 / 100%, 0.05% noise 87 / 68%, so the 14-chip 0.05% mean is 93.2%.** All 0% before. After: no noise **100% on 12 of 12 chips**; 0.025% read noise 99.6% (CI 99.1-100, 8 chips); 0.05% read noise **95.8% (CI 91.2-99.3, 12 chips)**, 9 of 12 >= 95%, worst chips 12 and 22 at 80%. Paired with seed 0 on chips 20-25: no noise 95.3% (seed 0, chip 22 at 72%) vs 100%; 0.05% noise 81.2% vs 95.5%. [verified, `rq_m110_s1_chipfine_005.csv`, `rq_m110_s1_chipfine_005_b.csv`, `cs_m110_s1_chipfine_005_c12/13.csv`]
  - **Seed-1 calibration pooled, 18 chips (15 Dec 23:35 IST; chips 0-3, 8-15, 20-25; laptop + codespace + jane):** all 0% before. After: no noise **99.9% (CI 99.8-100)**, 18/18 chips >= 95%; 0.025% noise 98.7% (CI 97.4-99.7, 14 chips); 0.05% noise **93.1% (CI 88.7-96.9)**, 10/18 >= 95%, worst chip 15 at 68%. Seed 0 at 0.05% noise: 81.7% (12 chips). Jane chips 8-11: 100/100/100/100, 100/100/100/98, 93/98/93/88. [verified, `rq_m110_s1_chipfine_005*.csv`, `cs_m110_s1_chipfine_005_c12-15.csv`, `rq_m110_s1_chipfine_005_j_c8-11.csv`]
  - **Seed-2 net (16 Dec 03:36 IST, laptop T-L4, chips 20-25):** hw-refined chip median 72k km. Calibration: before 0% on all, after no noise 100% on 6/6; 0.025% noise 99.8%; 0.05% noise **97.3%** (98/98/93/99/97/99). Same chips at 0.05%: seed 0 81.2%, seed 1 95.5%. So seed 0 is the weak one; two of three seeds hold >= 95% at 0.05% noise. [verified, `rq_m110_s2_chipfine_005_c20-25.csv`] Update 04:27 IST, 12 chips (0-3, 12-13, 20-25): no noise 100% (12/12), 0.025% 99.9%, 0.05% **96.9% (CI 94.6-98.7)**, 10/12 >= 95%, worst chip 13 at 86%. [verified, `rq_m110_s2_chipfine_005_c*.csv`]
  - **Seed-1 net, DAC 14 / ADC 12 + calibration, chips 30-35:** no noise 99.5% (CI 98.8-100; 100/99/100/100/100/98), 0.05% noise 91.2% (CI 87.5-94.5). Seed 0 on the same chips: 88.7% and 71.3%. So the converter loss is much smaller for seed 1. [verified, `rq_m110_s1_chipfine_005_d14a12.csv`]
  - **Seed-2 net, DAC 14 / ADC 12 + calibration, chips 30-35 (16 Dec 05:25 IST):** no noise 94.8% (77-100), 0.05% noise 81.2% (47-97). Seeds on the same chips: seed 0 88.7/71.3%, seed 1 99.5/91.2%, seed 2 94.8/81.2%. The converter loss varies a lot between seeds. [verified, `rq_m110_s2_chipfine_005_d14a12_c30-35.csv`]
  - **Jane overnight 15-16 Dec (pushed 16 Dec 09:00 IST after jane's GitHub login; verified):**
    - Band 50 C + 0.025% noise, seed 0, chips 68-69: centre 92%, 47.5 C 86.5%, 52.5 C 98% -> band pool now 20 chips.
    - Band 100 C with 0.01% noise (vs 0.025%), chips 64-67: centre 48.5% (was 41%). Per chip, 97.5/102.5 C: 86/85, 28/4, 96/100, 5/0 (0.025%: 76/72, 0/0, 83/80, 7/0). Less noise helps the two good chips; chips 65 and 67 stay broken, so the hot-band loss is chip-dependent, not only read noise. [`jane_m110_calib_band100_rn010_c64-67.csv`]
    - Seed-1 band 50 C + 0.025% noise, chips 12-15: centre 95.7%, 47.5 C 84.0%, 52.5 C 78.2% (seed 0 on 18 chips: 95.7 / 91.6 / 94.9%). [`jane_m110_s1_calib_band50_rn025_c12-15.csv`]
    - Seed-1 DAC14/ADC12 chip 38: 100% / 94% (0 / 0.05% noise). Chips 36, 37, 39 were partial (jane stopped) and are being rerun by the day queue.
  - **Seed-2 pools after jane day queue (16 Dec 13:35 IST):** calibration 16 chips (0-3, 8-13, 20-25): no noise 100%, 0.025% 99.9%, 0.05% **96.5% (CI 94.3-98.3)**, 12/16 >= 95%. DAC14/ADC12 9 chips (30-35, 37-39): 94.0% (CI 89.0-97.8) / 0.05% noise 79.3% (CI 67.3-89.4). [verified, `rq_m110_s2_chipfine_005*_c*.csv`]
  - **Seed-2 band 50 C + 0.025% noise, chips 12-15 (jane, 16 Dec 13:53 IST):** centre 97.5%, 47.5 C 89.2%, 52.5 C 99.8% (seed 1 same chips 95.7 / 84.0 / 78.2; seed 0 18 chips 95.7 / 91.6 / 94.9). Seed-1 DAC14 chip 39: 100% / 94%. [verified, `jane_m110_s2_calib_band50_rn025_c12-15.csv`]
  - **Overnight 16-17 Dec pools (verified 07:30 IST, figure seed-comparison.png):**
    - Calibration 0.5% spread, no noise / 0.05% noise: seed 0 95.3% (30 chips) / 78.7% (22); seed 1 100% (32) / 94.1% (32); seed 2 96.8% (32) / 90.8% (32). Seed-2 chip 32 is the first chip calibration did not rescue (0% / 23%); seed-0 chip 14 37%.
    - DAC14/ADC12: seed 0 90.8 / 71.3% (20); seed 1 97.6 / 86.4% (19); seed 2 95.4 / 74.8% (22).
    - Band 50 C + 0.025% noise, 47.5 / 50 / 52.5 C: seed 1 94.5 / 98.6 / 90.8% (16 chips); seed 2 90.8 / 96.3 / 96.1% (16).
    - Band 100 C with 0.01% noise, 10 chips: 80.7 / 73.3 / 60.1% (wide CI); per chip at 100 C: 7 chips 85-100%, chips 65, 67 at 0-9%, chip 70 48%. Hot-band loss is chip-dependent.
    - Converter map after calibration, seed 1, 4 chips (no noise / 0.05%): DAC13/ADC12 93.8 / 85.8%; DAC12/ADC12 79.0 / 66.8%; DAC14/ADC10 67.7 / 51.3%. The ADC must stay at 12 bits; DAC 13 is nearly as good as 14.
    - Read averaging, seed 1, 2 chips: 0.1% noise 1/4/16 reads 86.5 / 97.5 / 99.5%; 0.2% noise 50.5 / 81 / 98%.
  - **Caveat on seeds:** the two training seeds share the warm start but differ a lot once read noise or 14-bit converters are added (about +15-20 points for seed 1). With two seeds we cannot say which is typical, so the paper should report both, not pick the better one. A third seed (T-L3) is queued. [interpretation]
  - **1% spread, 16 chips (codespace chips 70-77 added, 15 Dec).** Codespace after calibration, no noise: 0 / 72 / 0 / 72 / 0 / 37 / 0 / 94% (mean 34.4%, CI 9.0-61.4); at 0.025% noise 0 / 56 / 0 / 60 / 0 / 21 / 0 / 90% (28.4%). All 0% before. Pooled 16 chips, no noise: **44.0% (bootstrap CI 23.4-65.0)**, 4 of 16 chips >= 95%. So 1% spread is a coin flip per chip even with calibration; 0.5% is the practical spread limit. [verified, `cs_m110_chipfine_010_c70..77.csv`]
  - **Per-chip calibration rescues 0.5% spread (jane, chips 4-7).** Read noise 0: arrivals 0.5% -> **98%** (medians 115k-123k km, 3 chips at 100%, one at 93%), i.e. back to the ideal 8-bit ceiling. With 0.5% read noise: 1 read = 0% before and after; 16 reads = 9% -> 24% (one mild chip got worse, 36% -> 27%). So static spread is correctable; **per-read noise is the real wall** and needs heavy averaging. [verified against CSV; 4 chips; win-4050 chips 0-3 and 100-read results pending] Note `docs/review/2026-12-13-margin-chip-calibration-jane.md`.
  - **At 0.2% spread the same calibration is complete: 0% -> 100% on 4 of 4 chips**, medians 764.6k / 4.33M / 3.29M / 2.08M km -> **57.7k / 47.8k / 65.4k / 49.5k km**. That is *better* than the uncalibrated ideal 8-bit chip (136.8k km): the fine-tune absorbs part of the 8-bit quantisation as well as the spread, because it refines against the chip's true effective weights. With 0.5% read noise x 16 reads: 7.2% -> 30.8%, and no chip is degraded (unlike at 0.5% spread). Pooled over 4 chips x 2 spreads (0.2% and 0.5%): read noise 0 goes 0.3% -> **99.1%**, read noise 0.5% x 16 reads 8.1% -> **27.5%**. So the static spread wall is a wall for *unmeasured* chips only; **read noise is the binding constraint**, and the sweep to run next is 16 -> 100 reads (guidance runs every 2.9 days). [verified, 300 exact steps ~11 min/chip, 100 held-out starts each]
  - **Hardware map, no spread (codespace, 3 chips x 80 settings):** only ideal DAC + ideal ADC keep >= 95% (100%, 136k km). Best finite setting, ADC 12 + ideal DAC, gives 3.5-5%; any DAC <= 10 bits gives 0%. With 0.5% read noise nothing passes (about 6M km). So for this 8-bit net the DAC is the hard limit and the deployable path is digital inputs. [verified against CSV] Note `docs/review/2026-12-13-rq2-hwmap-codespace.md`.
  - **RQ1 across hardware settings:** Spearman(open-loop error, chip median miss) = 0.89 over 240 chip rows (p ~ 1e-83). Open-loop error does rank *hardware configurations*, even though it says ~nothing about which individual flight fails (per-flight rho ~ 0). Report both: they answer different questions. [verified]
  - **Spread tolerance curve (cloud, 13 Dec evening): the wall sits at 0.02-0.05% spread, not 0.5%.** Same net, ideal 8-bit DAC/ADC, no read noise, 10 chips x 100 flights per level (scored at 300k):
    - 0.01%: median chip 184k km, 80% of flights arrive, 7/10 chips >= 95%;
    - 0.02%: 245k km, 65%, 5/10 chips >= 95%;
    - 0.05%: 552k km, 1.7%, no chip;
    - 0.1%, 0.2%, 0.3%: 1.4M / 2.8M / 5.0M km, 0% on every chip;
    - 0.4-0.5%: 0-10%, from one lucky chip (chip 1, the same one that gave 78% on the laptop).
    - So the laptop's 16% at 0.5% was luck. Without calibration, a real 8-bit analogue array would need cell-to-cell spread under ~0.02%, about 250x tighter than the 5% spread in our spec defaults. Per-chip calibration is the only route left. [verified, single net, 10 chips; eval data regenerated on cloud and checked: ideal chip reproduces the laptop's 136.8k km / 100%] CSV: `docs/review/artifacts/margin-chip-aware/cloud_m110_spreadcurve.csv`.

## Things that did NOT work (report honestly)

- **Float "flatness" tricks:** noise injection, ASAM (sharpness-aware) and an open-loop consistency penalty changed nothing. The ideal 8-bit chip stayed at about 72M km. [pilot]
- **Training on a freshly drawn spread for every flight** (a curriculum from σ 0.25% to 2%): 13-43M km, 0% arriving. Random chip error has to be *measured and calibrated*, not averaged away in training, at least at our budgets. [pilot]
- **Bias-only tuning per chip:** plateaus at 1.6-2.6M km. [pilot]
- **Chip-in-the-loop evolution (CMA-ES on 8 digital output knobs of calibrated chips):**
  - It improved its fitness on its own 32 training flights.
  - On 200 fresh held-out flights it was no better, and slightly worse: chip 0 went 21% → 14%, chip 1 went 13% → 8%. That is overfitting.
  - The landscape is extremely sharp: a 0.003% relative change already costs flights.
  - Flight-only tuning moved a badly measured chip from 7.8M to 5.8M km, but still 0% arrived.
  - [pilot] Source: `docs/review/2026-12-13-chip-evolution.md`, commit c572bf5. For RQ5 it would need at least 128 fitness flights, shared noise draws, held-out acceptance, and about 10× the budget.

## Per-chip calibration plus read averaging (the route that works so far)

- **Measure every cell once on the ground, fine-tune the net to that chip's real weights, then re-program it.**
  - On the T x 1.10 margin net this is now the strongest lever measured: it turns 0.5 % and 0.2 % spread chips into 98-100 % arriving with no read noise, and 53.6k km median at 0.2 % (better than the ideal 8-bit chip).
  - On the earlier (T x 1.00) net, 1%-spread chips went from 25-110M km to a **322k-634k km median**.
  - Arrival under 300k on that older net was 40%, 26%, 0% and 0% over 4 chips.
  - At 2% spread: 930k km, 0%.
  - It is not free or unconditional: one mild chip (336k km uncorrected) got *worse* under 0.5 % read noise (36 % → 27 %), because the fine-tune fit its measured cells and added noise sensitivity. Calibrate a chip that measures badly.
  - [verified for the margin net; pilot for the older net] Sources: `docs/review/2026-12-13-margin-chip-calibration-jane.md`, `docs/review/2026-12-13-noise-immunity.md` (commit 507fcc8).
- **It needs read noise of about 0.05% or less per inference.** The spec's 0.5% gives 0%. Averaging N reads cuts noise by √N. Guidance runs every 2.9 days, so 100 reads cost no flight time. [pilot]
- **It needs cells measured to about 0.01-0.02%.** A 0.05% measurement error drops arrival to 3%. That means heavy read averaging during the ground step: about 4 minutes of read time, our estimate, not measured. [pilot]

## RQ3: asymmetric write errors (gap E model)

- **What matters is how many flips there are and whether they land on the top bits, not their direction.** 2,404 chips, 14-bit, everything else ideal:
  - 0% of chips with no flips failed (765 chips);
  - 22% failed with 1-3 flips, 78% with 4-10, and 100% with more than 10. [verified]
  - Source: `docs/review/2026-12-13-rq3-jane.md`, commit 01c8eec.
- **By error rate:** at 1e-7 almost nothing fails, at 1e-6 12-18% of chips fail, at 1e-5 about 80%, and at 1e-4 all of them. [verified]
- **Direction is not significant.**
  - At 1e-6, directional chips failed 13-18% of the time vs 12% for their symmetric twins (Fisher p ≈ 0.3-0.4).
  - At 1e-5 the strongly directional arm failed *less*: 67% vs 80% (p ≈ 0.05). [verified]
- **[retracted]** "Directional errors fail about 2× / 1.4× as often." That was an early n = 20 look, and the n = 100 test does not support it. Don't quote it.
- **The WER range was lowered to 1e-7 to 1e-4** (realised, after write-verify), because 1e-3 kills every chip through flips in the most significant bit. One write-verify retry turns Ray's raw 0.003 / 0.09 into about 9e-6 / 8e-3, which makes errors rarer but *more* asymmetric (ratio 30 → 900). That is our own arithmetic. [verified]
- **Top-slice write protection pays, but only partially.** An extra verify or a redundant copy on the k most significant bit slices (7.7 % of cells for k = 1, 23.1 % for k = 3 at 14 bits), with the total flip count held fixed so only the *placement* changes. 100 chips per cell, `gcnet_big_refined2.pt`, frozen 300k scoring:
  - at WER 1e-5, `overwrite`@ratio 1 asymmetric: median chip miss 3.27M → 1.69M → 0.85M → 0.55M km for k = 0/1/2/3; pooled arrival 6.7 % → 15.4 % → 16.7 % → 22.0 %;
  - the median chip goes from 0 % of its flights arriving to 8.5 %, against **11.0 % for a chip with no write errors at all**, so it recovers most of the write-error penalty but not the quantisation penalty;
  - k = 1 (7.7 % of cells) already buys 57 % of the k = 3 gain;
  - one realistic extra verify (top-slice rate ÷ 10 on the top two slices) captures 94 % of the ideal k = 2 gain: 3.27M → 0.99M km vs 0.85M for a perfect verify, so making the verify perfect buys almost nothing;
  - at WER 1e-6 it is single-flip insurance: the median never moves, but chips damaged beyond 3× clean fall from 10 % to 0 %;
  - symmetric twins improve too (1e-5 mean 15.7M → 2.16M km), so the fix is slice-location-specific, not direction-specific; the asym/sym ratio drops 1.02 → 0.65. [verified]
  - all three write protocols show the same shape and size (`reset_then_write` 3.17M → 0.59M km, 8.3 % → 21.0 % pooled arrivals), so the finding is a property of where the flips land, not of the write scheme;
  - Source: `docs/review/2026-12-13-rq3-protection.md`, full grid complete (6,004 chip rows).
  - **Observation, not a claim:** at 1e-5 with k = 3, the pooled arrival rate (22%) is *above* the flip-free 14-bit chip's (11%; 14.3% is the mean of the 1e-6 asymmetric k = 0 chips, not the flip-free chip). This might be low-slice flips acting like dither on the 14-bit rounding. It is untested and needs a deliberate low-slice noise sweep. If it holds, it's a cheap fix worth its own line in RQ2. [untested]
- **RQ3 on the margin net (cloud, 13 Dec evening).** Same gap E model (overwrite, ratio 30, matched realised BER), `gcnet_m110_hw_w8.pt` on an otherwise ideal 8-bit chip, 10 chips x 100 flights, 300k gate:
  - WER 1e-6: 0-1 flips per chip, all 10 chips at 100% (median 136.9k km, same as clean).
  - WER 1e-5: only **4-6 flips per chip** (of ~480k cells), yet pooled arrivals fall to **65%** and 5/10 chips drop below 95% (three to 0%).
  - Protect top slice (k = 1, 14% of cells at 8 bits): **84%**, 7/10 chips at 100%.
  - Protect top 3 (k = 3, 43% of cells): 55%, worse than k = 1. With the flip count held fixed, the same 4-6 flips move into slices 0-3. At 8 bits those slices are still worth 1-8 LSB, and this net breaks at 0.1-0.25 LSB of random error. So the "same flip count" test is harsh for 8-bit chips. A real verify removes flips rather than moving them; that version is untested here.
  - Compared with refined2 at 14 bits (median chip 0% at 1e-5), the margin net is far more tolerant, but the net, the bit width and the chip count all differ, so don't present it as a margin effect without a matched run. [pilot, 10 chips; CSV `docs/review/artifacts/margin-chip-aware/cloud_m110_rq3.csv`]

## RQ4: temperature on calibrated chips (cloud, 13 Dec night)

- **A chip calibrated at 25 C stops flying after +5 C.** Margin net, 0.5% spread, per-chip calibration at 25 C (chips 12-15), then the programmed chip is warmed (R_P fixed, TMR falls linearly to 0.7x at 125 C) and flown on 100 held-out starts. Mean arrival over 4 chips:
  - 25 C: 83% (chips 81 / 100 / 52 / 100%).
  - Uncorrected: 0% at every temperature from 30 C up (median 44M km at 30 C). A 5 C rise shrinks the conductance step by only ~0.6%, but that is a systematic weight error the 8-bit net can't absorb.
  - With a temperature sensor + one digital gain per layer (decoder uses the step at the actual temperature, cells not re-measured): 30 C 66%, 35 C 34%, 50 C and above 0% (median 0.68M km at 50 C, 6.9M at 125 C). The gain fix fails because each cell's spread makes it drift slightly differently, and the calibration was fitted to the exact 25 C cell values.
  - Ideal chip (no spread) check: 125 C uncorrected 314M km, with the gain fix 100%, so the residual failure is the spread x temperature interaction.
  - Implication: calibrate at the operating temperature, or store calibrations per temperature band and switch by sensor.
  - **Lower spread widens the temperature window (codespace C2, 0.2% spread, calibrated at 25 C, gain fix):** both chips 100% at 25 and 30 C, 100 / 92% at 35 C; chip 16 still 100% at 50 and 75 C, chip 17 0% from 50 C. Compare 0.5% spread: 34% at 35 C, 0% at 50 C. The leftover temperature error scales with the spread, so tighter cells need fewer calibration bands. [verified, 2 chips, `cs_m110_calib_temp_002.csv`]
  - **Per-band calibration works within about ±5 C (cloud, chips 12-13 calibrated at 50 C, 0.5% spread).** At 50 C: 100% / 100%. With the sensor + gain fix: 45 C 68 / 100%, 48 C 99 / 100%, 52 C 100 / 96%, 55 C 100 / 88%, 60 C 100 / 27%, 40 C 0 / 100%. Without the fix, ±2 C already gives 0%. So a table of calibrations every ~10 C (worst case ±5 C away) plus the gain fix keeps a calibrated chip flying; ±10 C is chip-dependent. [pilot, 2 chips, `cloud_m110_calib_band50.csv`]
  - **Same at 100 C (TMR already down to 0.92x):** calibrated at 100 C: 100 / 99%. Gain fix: 95 C 90 / 83%, 105 C 90 / 92%, 90 C 40 / 28%, 110 C 2 / 33%. So ±5 C holds (83-92%) at the hot end too, and ±10 C does not. Recommendation: a calibration table every 10 C or finer. [pilot, 2 chips, `cloud_m110_calib_band100.csv`]
  - **Band calibration + 0.05% read noise (the full stack; chips 14-15, calibrated at 50 C):** at 50 C 71 / 46%; with the gain fix at ±2.5 C 61-68 / 36-68%, at ±5 C 36-54 / 17-78%. Roughly 50-60% of flights arrive. That is lower than the 82% codespace saw at 25 C with the same noise on other chips. Chips 14-15 were the weaker pair in K1 (52% / 100% at 25 C), and the no-noise control on the same chips (K5) gives 98 / 100% at 50 C, 87 / 84% and 85 / 100% at ±2.5 C, 68 / 36% and 53 / 93% at ±5 C. So on these chips 0.05% read noise costs 30-50 points, more than the 16 points codespace saw at 25 C; temperature offset and read noise add up. [pilot, 2 chips, 100 flights each, read noise makes single numbers move ±10 points; `cloud_m110_calib_band50_rn.csv`, `cloud_m110_calib_band50_c1415.csv`]
  - **Halving read noise to 0.025% (≈0.5% over 400 reads, K6, chips 14-15):** at 50 C 87 / 86%; ±2.5 C with gain fix 70 / 70% and 74 / 98%. Chips 12-13 (K7): 96 / 88% at 50 C, 81-100% / 83-90% at ±2.5 C. **Over 4 chips: 89% at the band centre, 83% at ±2.5 C.** So calibration every 5 C, a temperature sensor + gain fix, and ~400 averaged reads keep a 0.5%-spread chip at 83-89%. [pilot, 4 chips x 100 flights, `cloud_m110_calib_band50_rn025.csv`] [verified, 4 chips, `scripts/33_calib_temp.py`, CSV `docs/review/artifacts/margin-chip-aware/cloud_m110_calib_temp.csv`]
  - **Band calibration at 100 C + 0.025% noise, 4 chips (jane N-J2, 15 Dec 07:01):** at the band centre 77 / 0 / 88 / 0% (mean 41%); with gain fix at 97.5 C 76/0/83/7%, at 102.5 C 72/0/80/0%; uncorrected +-2.5 C = 0%. Without read noise the same recipe at 100 C gave 99-100% at the centre (cloud chips 12-13, `cloud_m110_calib_band100.csv`). So when hot (TMR ~0.78x), 0.025% read noise is no longer enough: half the chips fail. Hot operation needs more read averaging (or a heater). [verified, 4 chips, `jane_m110_calib_band100_rn025.csv`]
  - **Band calibration at 50 C + 0.025% noise, 18 chips (15 Dec 06:07, adds jane N-J1 chips 60-63: 99/100/98, 85/90/96, 97/95/94, 100/99/94% at 47.5/50/52.5 C):** **95.7% at the band centre (CI 93.3-97.8), 91.6% at 47.5 C (CI 86.9-95.7), 94.9% at 52.5 C (CI 91.5-97.7)**. [verified, + `jane_m110_calib_band50_rn025_c.csv`]
  - **Band calibration at 50 C + 0.025% noise, 14 chips (15 Dec 00:38, adds jane E-J4 chips 46-49: 99/97/96, 100/100/100, 94/100/100, 100/100/98% at 47.5/50/52.5 C):** **95.6% at the band centre (CI 92.8-98.1), 90.6% at 47.5 C (CI 85.0-95.6), 94.8% at 52.5 C (CI 90.4-98.3)**. [verified, + `jane_m110_calib_band50_rn025_b.csv`]
  - **Band calibration at 50 C + 0.025% noise, 10 chips (14 Dec night, adds jane E-J2 chips 42-45):** jane chips 42-45: 100/100/100, 87/91/87, 94/99/98, 97/98/99% at 47.5/50/52.5 C (gain fix off-centre); uncorrected +-2.5 C = 0% on all. Pooled 10 chips (12-15, 28-29, 42-45): **94.1% at the band centre (CI 90.7-97.3), 87.5% at 47.5 C (CI 80.8-93.8), 93.3% at 52.5 C (CI 87.6-98.0)**. [verified, + `jane_m110_calib_band50_rn025.csv`]
  - **Band calibration at 50 C + 0.025% noise, 6 chips (E-K2 adds chips 28-29, 14 Dec):** chip 28: 100% at 47.5 / 50 / 52.5 C (gain fix off-centre); chip 29: 86 / 96 / 94%. Pooled over chips 12-15 + 28-29: **92.2% at the band centre, 82.8% at 47.5 C, 91.5% at 52.5 C**. Without the gain fix, +-2.5 C is still 0%. [verified, `cloud_m110_calib_band50_rn025.csv` + `cloud_m110_calib_band50_rn025_k2.csv`]

## Radiation (future work, not in this paper)

- **The MTJ cell itself looks very hard to radiation.** Montoya et al., Sci. Rep. 2020: pMTJs were unaffected by gamma rays up to about 147 kGy. He et al., Sci. Rep. 2022: X-ray breakdown only at about 9-10 Mrad. Source: `docs/gap-F-aerospace.md` Part C.
- **The CMOS periphery (ADC, DAC, drivers) is the weak point** (Hajisadeghi, arXiv 2606.18978). We found no open-access upset rates for MTJ periphery, so modelling it now would be guessing.
- **Radiation-induced bit flips in stored cells look like write errors to the net.** So the RQ3 results (flip count and top bits) already give a first idea of the damage. Say this as a pointer only, not a result.

## Not done / out of scope (say so)

- No hardware or PCB (simulation only, until funded).
- No temperature results yet (RQ4).
- The ADC/DAC model is ideal: no nonlinearity, no IR drop, no back-hopping in the main runs.
- One task only (the Earth to 1.3 AU transfer). No landing task yet.
