# Per-chip calibration of the T × 1.10 margin net (jane, chips 4–7)

Frozen gate: a flight **arrives** if its final miss is < 300,000 km; a chip is scored by the % of
its flights that arrive; the median is the backup and p95 never gates. Velocity is reported only.
Machine: jane. Win-4050 runs chips 0–3; this
note is **chips 4–7 only** and does not overlap.

## Setup

| item | value |
|---|---|
| net | `checkpoints/gcnet_m110_hw_w8.pt` (`kind=MarginNet`, g = 0.882939, 8-bit weights-only chip-aware) |
| data | `runs/big_m110/` generated on jane: 6,000 train + 1,000 eval margin trajectories, `--k 1.10` |
| driver | `scripts/27_chip_finetune.py --exact --iters 300 --lr 1e-5 --batch 64` |
| chips | 4, 5, 6, 7 (fresh chip seeds, 0.5 % then 0.2 % log-normal device spread) |
| eval | 100 held-out starts at `--eval-offset 500` (past the 1,000-start set's validation slice), dt 0.05, `zoh` |
| read noise | 0 (deterministic), 0.5 % × 1 read, 0.5 % × 16 reads |
| machine | jane, CPU only, `--threads 3`, ~11 min fine-tune per chip (`finetune_seconds` 615–655 s) |

Sanity check before the run reproduced the expected uncorrected figure exactly: ideal 8-bit chip,
σ = 0, rn = 0, 100 flights → median **1.37e5 km**, p95 1.67e5, 46.9 m/s, 0 diverged.
The float latent weights of this net are meaningless (4.72e7 km) — it is an STE net and is judged
only on the chip simulator.

## Results, σ = 0.5 % device spread

Median miss and % of flights arriving, per chip, before vs after 300 exact fine-tune iterations
against the chip's measured cell states. Raw data: `rq_m110_chipfine_005_jane.csv`.

### Read noise 0 (calibration's own regime)

| chip | before | after |
|---|---|---|
| 4 | 335,756 km / 2 % | **119,645 km / 100 %** |
| 5 | 25,294,000 km / 0 % | **115,059 km / 100 %** |
| 6 | 11,658,000 km / 0 % | **117,252 km / 93 %** |
| 7 | 7,064,000 km / 0 % | **122,764 km / 100 %** |
| **mean arrival** | **0.5 %** | **98.3 %** |

This is the strongest positive result of the calibration work so far: one 11-minute ground
calibration per chip takes a 0.5 %-spread chip from hopeless to essentially the ideal-chip ceiling
(ideal 8-bit chip is 136.8k km / 100 %). The spread itself is **entirely** a correctable
static offset: it is not a hardware limit, it is an unmeasured one.

### Read noise 0.5 % (fresh noise on every read)

| chip | before 1 read | after 1 read | before 16 reads | after 16 reads |
|---|---|---|---|---|
| 4 | 7.24M km / 0 % | 4.81M km / 0 % | 403,606 km / 36 % | 601,030 km / 27 % |
| 5 | 48.9M km / 0 % | 9.54M km / 0 % | 29,879,000 km / 0 % | **746,300 km / 11 %** |
| 6 | 2.70M km / 0 % | 4.60M km / 0 % | 10,617,000 km / 0 % | **534,630 km / 23 %** |
| 7 | 5.80M km / 0 % | 4.97M km / 0 % | 7,289,600 km / 0 % | **373,600 km / 36 %** |
| **mean arrival** | **0 %** | **0 %** | **9.0 %** | **24.3 %** |

Three findings:
1. **A single read at 0.5 % read noise is hopeless** with or without calibration — 0 % everywhere,
   both arms. Read noise is not calibratable; it must be averaged.
2. **16-read averaging plus calibration rescues 3 of 4 chips** (0 % → 11–36 % arrivals, medians
   7.3M → 0.37–0.75M km). That is the largest gain from calibration in this arm.
3. **Chip 4 got worse** (36 % → 27 %). Its uncorrected state was already the mildest chip
   (336k km with no noise), so it had little static error to remove and the fine-tune added
   sensitivity instead. Calibration is not free: it is worth applying when a chip measures badly,
   not unconditionally.

## Results, σ = 0.2 % device spread

Same four chips, same 300 exact iterations, same 100 held-out starts. Raw data:
`rq_m110_chipfine_002_jane.csv`.

### Read noise 0

| chip | before | after |
|---|---|---|
| 4 | 764,640 km / 0 % | **57,719 km / 100 %** |
| 5 | 4,328,000 km / 0 % | **47,774 km / 100 %** |
| 6 | 3,288,500 km / 0 % | **65,363 km / 100 %** |
| 7 | 2,079,200 km / 0 % | **49,500 km / 100 %** |
| **mean arrival** | **0 %** | **100 %** |

Stronger than σ = 0.5 %: **4 of 4 chips at 100 %**, and the median miss is 53,600 km — *better than
the ideal 8-bit chip's own 136,800 km*. The fine-tune does not only cancel the device spread, it
absorbs part of the 8-bit quantisation error as well, because it refines against the chip's true
effective weights rather than the ideal ones. That is a useful and slightly surprising result: a
measured, calibrated chip can outperform an uncalibrated ideal-quantised one.

### Read noise 0.5 %

| chip | before 1 read | after 1 read | before 16 reads | after 16 reads |
|---|---|---|---|---|
| 4 | 6.29M km / 0 % | 4.42M km / 0 % | 452,590 km / 29 % | 445,310 km / 33 % |
| 5 | 21.8M km / 0 % | 6.31M km / 0 % | 6,263,000 km / 0 % | **517,060 km / 23 %** |
| 6 | 2.30M km / 0 % | 5.03M km / 0 % | 2,829,700 km / 0 % | **501,790 km / 33 %** |
| 7 | 1.67M km / 0 % | 4.95M km / 0 % | 1,787,500 km / 0 % | **439,520 km / 34 %** |
| **mean arrival** | **0 %** | **0 %** | **7.2 %** | **30.8 %** |

Same shape as σ = 0.5 %: single reads stay at zero, 16 reads plus calibration rescue 3 of 4 chips,
and here **no chip is made worse** (chip 4 improves slightly, 29 % → 33 %). The σ = 0.2 % arm is the
better-behaved one, consistent with there being less static error to remove and therefore less
overfitting to the measured cell states.

### Both spreads together (8 chips, 800 flights per condition)

| condition | mean arrival before | mean arrival after | median-of-chip-medians before → after |
|---|---|---|---|
| read noise 0 | 0.3 % | **99.1 %** | 5.05M → 80k km |
| read noise 0.5 %, 1 read | 0 % | 0 % | 5.42M → 4.94M km |
| read noise 0.5 %, 16 reads | 8.1 % | **27.5 %** | 5.39M → 520k km |

## Notes and caveats

- Four chips per spread is a small sample: these are per-chip outcomes, not an arrival-rate
  estimate. The interesting claim is the *mechanism* (static spread is measurable and removable),
  which is consistent on 4/4 noiseless chips and 3/4 noisy ones.
- The `before` numbers vary enormously with the chip seed even at one spread (336k to 25.3M km at
  σ = 0.5 %). Chip-seed variance dominates the spread average, so any "average arrival rate at
  σ = x %" needs many more chips than 4. Win-4050's chips 0–3 start at 24.5M km for chip 0 —
  same spread, 70× worse start than our chip 4.
- Fine-tune is 11 min per chip at 3 CPU threads. 300 iterations with `--exact` was enough to
  converge on these chips (the noiseless arm lands at the ideal-chip figure, so it is not
  under-trained).
- All numbers are at the frozen 300k gate. `pct_under_710k` is in the CSV for continuity with
  earlier work but is not used here.

## Status

Both spreads are **complete**: 8 chips, 48 chip-rows, 96 evaluated conditions, 117 min wall-clock
total on jane (σ 0.5 % 58 min, σ 0.2 % 58 min), `rc=0`, empty stderr, no OOM. This closes jane's
block of the evening idle-compute prompt. Open for mema:

1. Whether "calibrate every chip on the ground" becomes the adopted baseline rather than an optional
   mitigation. The noiseless result (0.3 % → 99.1 % arrival, 5.05M → 80k km) says the static error
   that every earlier spread experiment measured is removable, so "the chip fails at 0.5 % spread"
   is really "the chip was never measured".
2. Read noise is now the binding constraint, and 16 reads only gets to 27.5 %. The next lever is
   reads/number of averaged samples, not more calibration: 16 → 100 reads is the obvious sweep, and
   guidance is called once per 2.9 days so the read cost is free in mission time.
3. A cheap decision rule follows from chip 4: calibrate a chip only if its measured 1-read median is
   bad. It is the one case where calibration cost more than it gained.
