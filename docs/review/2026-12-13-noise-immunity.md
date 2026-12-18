# Noise immunity pilots: making the net survive random chip error (cloud, 13 Dec 2026)

mema asked on 13 Dec to "make it noise immune". The task and tolerance are frozen: the T×1.10 margin transfer counts as a success if the per-flight miss is under 300,000 km, and each chip is scored by the % of flights that arrive.

The coordinator asked for three routes on cloud CPU (4 cores). win-4050 already runs margin + spread-aware chip-aware training, so that is not repeated here.
1. Per-chip calibration.
2. Mixed precision for the precision-hungry layer 2.
3. Training with fresh random spread at a growing sigma.

Everything is judged on the full MTJ simulator (`gcnet/mtj.py`). All of this is **preliminary**: a small-data T×1.10 net, one seed per setting, and 2–4 chips × 100 held-out flights.

## Short answer

- **Per-chip fine-tuning is the only route that moves the chip into the right range. It is not yet enough on its own.**
  - Method: program the chip, measure every cell in both states, then refine the weights against *that* chip's real effective weights and re-program it.
  - At 1% spread it took all 4 chips from **25–110M km (0% arriving)** to a **322k–634k km median** in 300 CPU steps (about 25 min per chip on one core). That is 61–100% under 710k.
  - Under the frozen 300k tolerance, **only 2 of the 4 chips get flights in (40% and 26%; the other two 0%)**. At 2% spread: 930k km, 0%.
  - For comparison, the same net on a perfect 8-bit chip, which is its ceiling, has 57% arriving at a 276k km median. It sits right at the threshold, so a stronger base net is needed before these % figures mean much.
  - A spacecraft carries one chip, so a one-off ground calibration per chip is affordable. It adds no cells.
- **Two things then decide whether it holds up in flight:**
  - **Read noise.** The calibrated chip needs ≲0.05% read noise per inference. The spec value of 0.5% gives 0%. Read noise is fresh on every read, so calibration cannot remove it; averaging N reads cuts it by √N. Guidance runs once every 2.9 days, so 100 reads per inference costs nothing in time. Results of the direct check are in §3.3.
  - **Measurement precision.** Measuring the cells with 0.05% error already drops the result to 3% arriving. Calibration needs each cell measured to roughly 0.01–0.02%, which means heavy read averaging during the ground step.
- **Mixed precision does not make the chip fly.**
  - 2 cells per bit in layer 2 (+48% cells) cuts the miss about 3×.
  - 4 cells per bit and a digital layer 2 add nothing.
  - 0% arrive in every case, even at 0.5% spread. All four layers carry random error, so fixing only layer 2 is not enough.
- **Fresh-spread-per-flight training with a growing sigma** (σ 0.25% → 2%, 160 CPU steps) did not get any flights to arrive (13–43M km). That is the same story as yesterday's random-noise injection. Random error has to be *known* (calibrated) rather than *averaged over* (trained against) at these budgets.
- **DAC 10 / ADC 12 rounding is a separate, deterministic problem.**
  - The 8-bit chip-aware net breaks on it even with zero spread: 57% arriving → 0%.
  - Putting DAC/ADC inside the per-chip fine-tune reached only 2.2M km in 200 steps.
  - So DAC/ADC belong in the base chip-aware training, which is what win-4050's exact stand-in does.

**Recommendation (cheapest per % arrived):** per-chip ground calibration (fine-tune) plus read averaging. It adds no extra cells and needs one calibration of about 25 CPU-minutes per chip. Do it on top of the win-4050 net trained with DAC/ADC/spread in the loop: that net starts closer, and its higher ceiling is what the 300k tolerance needs. Skip extra cells for layer 2 and skip spread curricula.

## 1. Setup

- **Net:** `runs/cloud_margin/k1.10/thr_q8.pt`, the T×1.10 margin net from yesterday's pilot. It was chip-aware trained for 8-bit weights, with 6k training trajectories (`docs/review/2026-12-13-robustness-pilots.md` §4.3). It is local only.
  - Its ceiling on a perfect 8-bit chip (no DAC/ADC/spread/noise): **57% arriving, 276k km median** (100 held-out flights).
  - It is weaker than the full-data net win-4050 is building, so read the % arrived **relative to 57%**.
- **Chip:** 8-bit differential bit-sliced weights, TMR 150%, spread σ (log-normal per cell, fixed per chip), read noise (fresh per read). Weights-only (no DAC/ADC) unless stated, to isolate the random part. Where used, DAC 10 / ADC 12 has per-column range.
- **Flights:** 100 held-out T×1.10 starts, ZOH, dt 0.01. Success: miss < 300k km. The 710k column is given only for comparison with yesterday's notes.
- **Code:**
  - `gcnet/immunity.py`: chip builder with layer-2 options, device-aware re-mapping, bias tune, per-chip fine-tune (`chip_finetune`, optional `exact` DAC/ADC mode), per-flight spread stand-in, and spread curriculum.
  - `scripts/25_immunity_eval.py` (routes 1a/2), `26_spread_train.py` (route 3), `27_chip_finetune.py` (route 1b).
  - CSVs are in `docs/review/artifacts/2026-12-13-noise-immunity/`.

## 2. The DAC/ADC side-finding (deterministic part)

Same net, zero spread, zero read noise, 2 chips:

| DAC | ADC | % arrived | median |
|---|---|---|---|
| ideal | ideal | 57% | 276k km |
| ideal | 12 bits, per column | 23% | 641k |
| 10 bits | ideal | 0% | 7.0M |
| 10 bits | 12 bits | 0% | 6.9M |

The net was trained for 8-bit weights only. It needs DAC/ADC rounding in its training too (win-4050's `--standin exact` runs).

## 3. Route 1: per-chip calibration

### 3.1 Device-aware re-mapping (no training)

Measure every cell in both states. Then, for each weight, pick the code whose *actual* differential value is closest to the intended code. We also tried codes where both columns hold bits, which gives more reachable values.

- At σ = 1%, mean |weight error| fell from 0.6–0.8 LSB to 0.10–0.25 LSB, and layer-output error fell about 2.3×.
- But the largest weights keep about 1% relative error (all their high slices are "on", each with spread, and there is no spare code above ±127). That still kills the flight.
- Result: 0% arrived at σ 0.5–2%, with 3 chips per setting.

### 3.2 Per-chip fine-tune of the digital biases only

This uses a closed loop on one fixed chip, with straight-through gradients via the measured effective weights. Chip 0 at σ 1%:
- 30 steps: 54M → 3.9M km;
- 150 steps: 2.6M (lr 1e-4) or 1.6M km (lr 3e-4).

It plateaus far above 300k.

### 3.3 Per-chip fine-tune of all weights (the one that works)

Method:
1. Program the chip.
2. Measure every cell (P and AP conductance).
3. Refine the latent weights and biases with Adam. The forward pass uses *this chip's* effective weights for the current integer codes (straight-through). The per-column digital scales stay fixed.
4. Every 25 steps, validate on 100 separate training starts and keep the best.
5. Re-program the final codes.

Settings: 300 steps, 64 flights per step, dt 0.05, lr 1e-5 with cosine decay to 1e-6, throttle lr 1e-4. That is about 25 min per chip on one CPU core with 4 jobs running.

**Without read noise, σ = 1%:**

| Chip | Before | After | % arrived | % < 710k |
|---|---|---|---|---|
| 0 | 54M km, 0% | 353k km | **26%** | 85% |
| 1 | 4.1M km, 0% | 322k km | **40%** | 100% |
| 2 | 96M km, 0% | 634k km | 0% | 61% |
| 3 | 111M km, 0% | 565k km | 0% | 78% |
| 0, σ = 2% | 112M km, 0% | 930k km | 0% | 32% |

(A first 150-step run at constant lr 1e-5 gave chip 0 34% arriving. Constant lr oscillates; cosine decay is steadier.)

**Read noise after calibration (σ = 1%).** Chips 2 and 3 show the same pattern: 0.05% per read takes them from 61%/78% to 45%/38% under 710k, and 0.5% gives 0%. These are per-read noise levels; averaging N reads at 0.5% gives 0.5%/√N.

| Per-read noise | Equivalent reads at 0.5% | Chip 0 | Chip 1 |
|---|---|---|---|
| 0 | ∞ | 26% (353k) | 40% (322k) |
| 0.05% | 100 | 18% (576k) | 13% (486k) |
| 0.1% | 25 | 10% (756k) | 2% (917k) |
| 0.2% | 6 | 1% (1.8M) | 0% (1.7M) |
| 0.5% (spec) | 1 | 0% (6.5M) | 0% (3.4M) |

**Direct read-averaging check** (chip 1, σ 1%, read noise 0.5%, real repeated reads averaged; weights-only chip, so no ADC):

| Reads averaged | Median | % arrived | % < 710k |
|---|---|---|---|
| 1 | 4.4M km | 0% | 0% |
| 16 | 807k km | 3% | 45% |

16 reads is equivalent to 0.125% per read, and the result sits between the 0.1% and 0.2% rows above, as predicted. The 100-read run was stopped because it was too slow on CPU. By the table it should behave like the 0.05% row.

**Measurement precision.** Chip 0, σ 1%, with the cell conductances measured with a relative error:
- 0.2% error: 0% arriving (7.7M km);
- 0.05% error: 3% arriving (1.26M km);
- exact measurement: 26%.

So calibration needs roughly 0.01–0.02% conductance precision. With single reads at about 0.5–1% noise, that means about 1,000–10,000 averaged reads per cell state during the ground step. This is an estimate, not measured: at an assumed 100 ns per read, about 0.5M cells × 2 states × 2,500 reads is about 4 min of read time.

**DAC 10 / ADC 12 inside the fine-tune** (`--exact`, chip 0, σ 1%, 200 steps): 2.2M km, 0% arriving. It is not converged, and the base net was never trained with DAC/ADC (§2).

## 4. Route 2: mixed precision for layer 2

Three chips × 100 flights per cell, weights-only chip, no calibration. Medians are in km; % arrived is 0 everywhere.

| Fix | Extra cells | σ 0.5% | σ 1% | σ 2% | σ 1% + 0.5% read noise |
|---|---|---|---|---|---|
| none | 0 | 25M | 54M | 109M | 63M |
| re-mapping | 0 (calibration) | 25M | 53M | 55M | 56M |
| layer 2: 2 cells per bit | +229k (+48%) | 9.6M | 18M | 23M | 9.5M |
| layer 2: 4 cells per bit | +688k (+144%) | 11M | 23M | 52M | 21M |
| layer 2 on a digital 8-bit MAC | −229k cells, +16k digital MACs | 29M | 60M | 91M | 59M |

All of these are in the failure regime, where the median miss is not monotone. The point is that no variant gets any flights in. Spread in layers 0, 1 and 3 alone is enough to break the flight, so precision in one layer cannot fix it.

Cell count of the net: (6·128 + 2·128·128 + 128·4) weights × 2 columns × 7 slices ≈ 477k cells; layer 2 alone is 229k.

## 5. Route 3: training with fresh spread per flight

`scripts/26_spread_train.py`: every flight of every step flies on its own freshly drawn chip (bit-sliced, log-normal spread; fast stand-in). Curriculum σ 0.25% → 0.5% → 1% → 2%, 40 steps each, 48 flights per step, lr 3e-6, starting from the same net. Validation used 100 flights on per-flight chips at the current σ.

| σ stage | Median | % arrived |
|---|---|---|
| 0.25% | 13.5M km | 0% |
| 0.5% | 19.7M | 0% |
| 1% | 31M | 0% |
| 2% | 43M | 0% |

It never recovered, even at 0.25%. Learning to fly *any* random chip needs a much flatter net than this one. The per-chip route avoids that by learning *one known* chip.

## 6. Cost per % arrived (σ = 1%)

| Route | Extra hardware | One-off cost | % arrived (this net, ceiling 57%) |
|---|---|---|---|
| none | none | none | 0% |
| re-mapping | none | cell characterisation | 0% |
| layer 2: 2–4 cells per bit | +48% to +144% cells | none | 0% |
| layer 2 digital | 16k-MAC digital block | none | 0% |
| spread curriculum training | none | about 13 CPU-min per run | 0% |
| bias-only per-chip tune | none | characterisation + about 8 CPU-min | 0% |
| **full per-chip fine-tune** | **none** | **characterisation (about 0.01–0.02% precision) + about 25 CPU-min per chip** | **0–40% per chip (mean 17% over 4 chips; median 322k–634k km, all chips 61–100% under 710k), with no read noise; needs ≤0.05% per-read noise, i.e. about 100 averaged reads at the 0.5% spec** |

## 7. Next steps (mema's call)

1. **Combine:** per-chip fine-tune on top of the win-4050 net trained with DAC/ADC/spread in the loop, using `27_chip_finetune.py --exact --dac 10 --adc 12`. That net starts much closer, so the fine-tune should converge.
2. Add **read noise inside the per-chip fine-tune** (exact mode with read noise on). This could relax the 100-reads requirement.
3. Add an RQ2 axis "calibration: none / per-chip" next to TMR × ADC bits. Calibration is the difference between 0% and about 30–40% here.
4. For the paper: model cell-measurement precision honestly (§3.3). It is the hidden cost of calibration.

## Files

- `code/gcnet/immunity.py`
- `code/scripts/25_immunity_eval.py`, `26_spread_train.py`, `27_chip_finetune.py`
- `docs/review/artifacts/2026-12-13-noise-immunity/*.csv`
- `code/gcnet/robust.py`: `stats()` now also returns `pct_arrived` at the frozen 300k km.
- Nets and run files stay local in `code/runs/` (git-ignored). Nothing was promoted to `checkpoints/`.
