# Does per-chip calibration fix the converter (DAC/ADC) wall? (jane, chips 4–7)

Overnight queue tasks J2 and J3. Same net, data, driver and frozen gate as the earlier
calibration arms (`checkpoints/gcnet_m110_hw_w8.pt`, `runs/big_m110/`, 300 exact fine-tune
steps, 100 flights, chips 4–7, judged at read noise 0 with a single read).

The question: the codespace hardware map showed that **adding real converters breaks the
weights-only chip** even at zero spread — at read noise 0 only the ideal (infinite-bit)
converters held ≥95 % arrival; ADC 12 with an ideal DAC was 5 %. Here we ask whether the
same **per-chip calibration** that removes device spread also removes that converter penalty,
because the fine-tune can in principle absorb the DAC/ADC rounding as an effective-weight
distortion.

Reference points (σ 0.5 %, chips 4–7, no converters, after calibration): **98.3 % mean arrival**.

## J2 — DAC 10 / ADC 12 in the loop (both during the fine-tune and at judging)

Raw data: `rq_m110_chipfine_005_d10a12_jane.csv` (8 rows, rc=0, ~56 min).

| chip | before (DAC 10 / ADC 12) | after calibration | fine-tune |
|---|---|---|---|
| 4 | 5.22M km / 0 % | 634k km / **24 %** | 729 s |
| 5 | 40.0M km / 0 % | 722k km / **8 %** | 693 s |
| 6 | 6.68M km / 0 % | 1.26M km / **4 %** | 689 s |
| 7 | 7.92M km / 0 % | 831k km / **1 %** | 688 s |
| **mean arrival** | **0 %** | **9.2 %** | |

So calibration **helps but does not fix** the converter wall. It pulls the miss down by roughly
one order (5.2M–40M → 0.63M–1.26M km) yet arrival stays at 1–24 % (mean 9.2 %), versus 98.3 %
for the same chips with no converters. The residual ~600k km floor is the converter rounding
itself, which the fine-tune cannot remove because it is re-applied on every forward pass at the
same coarse levels.

## J3 — DAC 12 / ADC 12 in the loop

Raw data: `rq_m110_chipfine_005_d12a12_jane.csv` (8 rows, rc=0, ~38 min).

| chip | before (DAC 12 / ADC 12) | after calibration | fine-tune |
|---|---|---|---|
| 4 | 266k km / 55 % | **181.5k km / 86 %** | 726 s |
| 5 | 27.9M km / 0 % | **241k km / 67 %** | 691 s |
| 6 | 11.6M km / 0 % | **338k km / 39 %** | 688 s |
| 7 | 8.20M km / 0 % | **227k km / 58 %** | 689 s |
| **mean arrival** | **14 %** | **62.5 %** | |

The extra 2 DAC bits change the picture completely. Before calibration DAC 12 / ADC 12 already
arrives on 55 % of flights for the mildest chip (266k km), and after calibration the four chips
reach **86 / 67 / 39 / 58 % (mean 62.5 %)**. So the converter wall is mostly a **DAC-bits** problem,
exactly as the codespace map implied:

| config (σ 0.5 %, chips 4–7) | mean arrival after calibration |
|---|---|
| no converters | 98.3 % |
| **DAC 12 / ADC 12** | **62.5 %** |
| DAC 10 / ADC 12 | 9.2 % |

Two extra DAC bits recover ~53 of the 89 points between the DAC 10 arm and the no-converter
reference. So building a mission chip with a 12-bit DAC brings the converter penalty from
disqualifying to a ~36-point arrival tax that averaging or more DAC bits can close; a 10-bit DAC
does not.

## J4 — ideal DAC + ADC 12 (which converter is the wall?)

Raw data: `rq_m110_chipfine_005_dnone_a12_jane.csv` (8 rows, rc=0, ~46 min).

| chip | before (ideal DAC / ADC 12) | after calibration | fine-tune |
|---|---|---|---|
| 4 | 295k km / 53 % | **145k km / 97 %** | 709 s |
| 5 | 25.2M km / 0 % | **144k km / 99 %** | 714 s |
| 6 | 11.3M km / 0 % | **179k km / 78 %** | 685 s |
| 7 | 7.47M km / 0 % | **129k km / 99 %** | 667 s |
| **mean arrival** | **13 %** | **93.3 %** | |

This isolates the two converters. With a perfect DAC and only a 12-bit ADC, calibration reaches
**93.3 % mean arrival**, essentially the 98.3 % no-converter reference. So **the ADC 12 is not the
wall — the DAC is.** Stacking the four arms (σ 0.5 %, chips 4–7, after calibration):

| converter config | mean arrival |
|---|---|
| no converters | 98.3 % |
| **ideal DAC / ADC 12 (J4)** | **93.3 %** |
| DAC 12 / ADC 12 (J3) | 62.5 % |
| DAC 10 / ADC 12 (J2) | 9.2 % |

The ADC contributes ~5 points (98.3 → 93.3); the DAC contributes ~36 points at 12 bits (93.3 →
62.5) and ~84 points at 10 bits. A 12-bit ADC on the chip is affordable; the DAC is where the bits
must be spent, and 10 bits is disqualifying.

## J5 — DAC 12 + ideal ADC (completes the 2×2)

Raw data: `rq_m110_chipfine_005_d12anone_jane.csv` (8 rows, rc=0, ~43 min).

| chip | before (DAC 12 / ideal ADC) | after calibration | fine-tune |
|---|---|---|---|
| 4 | 260k km / 58 % | **181k km / 82 %** | 661 s |
| 5 | 28.4M km / 0 % | **223k km / 72 %** | 633 s |
| 6 | 11.1M km / 0 % | **291k km / 52 %** | 627 s |
| 7 | 7.40M km / 0 % | **197k km / 66 %** | 627 s |
| **mean arrival** | — | **68.0 %** | |

With a 12-bit DAC and a perfect ADC, calibration reaches **68.0 %** — so the DAC alone, at 12 bits,
costs ~30 points against the 98.3 % no-converter reference, and adding the 12-bit ADC on top (J3)
costs only ~5.5 more (68.0 → 62.5). Full 2×2 (σ 0.5 %, chips 4–7, after calibration, mean % arriving):

| DAC \ ADC | ideal ADC | 12-bit ADC |
|---|---|---|
| **ideal DAC** | 98.3 % (none) | 93.3 % (J4) |
| **12-bit DAC** | 68.0 % (J5) | 62.5 % (J3) |
| **10-bit DAC** | — | 9.2 % (J2) |

The two converters are nearly separable and the DAC dominates on both axes: moving the DAC from ideal
to 12-bit costs ~30 points, moving the ADC from ideal to 12-bit costs ~5. So for a mission chip the
12-bit ADC is cheap insurance and the DAC is the component that must be built well — 12 bits is the
minimum useful resolution and 10 bits is unusable even with per-chip calibration.

## J6 — DAC 14 + ADC 12 (how many DAC bits are enough?)

Raw data: `rq_m110_chipfine_005_d14a12_jane.csv` (8 rows, rc=0, ~46 min).

| chip | before (DAC 14 / ADC 12) | after calibration | fine-tune |
|---|---|---|---|
| 4 | 193k km / 84 % | **144k km / 96 %** | 711 s |
| 5 | 26.5M km / 0 % | **129k km / 97 %** | 683 s |
| 6 | 11.1M km / 0 % | **186k km / 87 %** | 681 s |
| 7 | 7.41M km / 0 % | **132k km / 94 %** | 687 s |
| **mean arrival** | — | **93.5 %** | |

With 14 DAC bits + ADC 12 the arrangement reaches **93.5 %**, statistically identical to the ideal-DAC
arm (J4, 93.3 %). So 14 DAC bits is **fully sufficient** — it is indistinguishable from an ideal DAC.
The DAC-bits curve (σ 0.5 %, chips 4–7, ADC 12, after calibration, mean % arriving):

| DAC bits | mean arrival | note |
|---|---|---|
| 10 | 9.2 % | unusable |
| 12 | 62.5 % | usable but a big tax |
| **14** | **93.5 %** | **≈ ideal (93.3 %)** |
| ideal | 93.3 % | ceiling with ADC 12 |

The knee is between 12 and 14 DAC bits: 12 already fixes the catastrophic 10-bit break but still costs
~30 points, while 14 recovers all of it. So the paper's recommendation is **≥ 14 DAC bits (14 is the
sweet spot; 12 is the floor if some loss is acceptable), ADC 12 is enough.**

## J7 — DAC 12 / ADC 12 at 0.2 % spread (does a cleaner chip shrink the converter tax?)

Raw data: `rq_m110_chipfine_002_d12a12_jane.csv` (8 rows, rc=0, ~46 min).

| chip | before (σ 0.2 %, DAC 12 / ADC 12) | after calibration | fine-tune |
|---|---|---|---|
| 4 | 520k km / 16 % | **201k km / 72 %** | 721 s |
| 5 | 4.99M km / 0 % | **236k km / 71 %** | 714 s |
| 6 | 3.38M km / 0 % | **252k km / 59 %** | 680 s |
| 7 | 1.68M km / 0 % | **165k km / 79 %** | 682 s |
| **mean arrival** | — | **70.3 %** | |

A cleaner chip helps only a little under the same converters: 0.2 % spread reaches **70.3 %** against
62.5 % at 0.5 % (J3), i.e. +8 points. Both are far below the no-converter result (100 % at 0.2 %, 98.3 %
at 0.5 %). So the ~30-point converter tax is essentially **independent of device spread** — it is the
DAC rounding itself, confirming that lowering spread cannot substitute for DAC resolution. (This also
matches J3's DAC-12 arm: the converter floor, not the spread, is what caps arrival once the chip is
calibrated.)

## Status

- **J2: complete** (8 rows, rc=0) — calibration does **not** clear a DAC 10 / ADC 12 wall (9.2 % vs 98.3 %).
- **J3: complete** (8 rows, rc=0) — DAC 12 / ADC 12 + calibration reaches **62.5 %**, i.e. DAC resolution, not calibration, is what fixes the converter wall.
- **J4: complete** (8 rows, rc=0) — ideal DAC + ADC 12 reaches **93.3 %**, so **ADC 12 is nearly free and the DAC is the converter wall**.
- **J5: complete** (8 rows, rc=0) — DAC 12 + ideal ADC reaches **68.0 %**, completing the 2×2: the DAC costs ~30 points at 12 bits and the ADC ~5.
- **J6: complete** (8 rows, rc=0) — DAC 14 + ADC 12 reaches **93.5 %**, i.e. **14 DAC bits is indistinguishable from ideal**; the useful knee is between 12 and 14, and 10 is unusable.
- **J7: complete** (8 rows, rc=0) — DAC 12 / ADC 12 at **0.2 % spread** reaches **70.3 %** (vs 62.5 % at 0.5 %), so the converter tax is essentially independent of device spread; a cleaner chip cannot substitute for DAC resolution.
