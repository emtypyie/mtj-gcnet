# Robustness pilots: time margin and flat-net training (cloud, 12–13 Dec 2026)

Cloud CPU pilots (4 cores, no GPU) asked for by mema on 12 Dec evening: "the cloud should do some compute too". These are **pilots**. They inform two open decisions; they are not a change of task. Everything below is preliminary: one seed, small data, short runs.

Everything is judged the way RQ2 will be judged: closed-loop ZOH flights (dt 0.01, control_dt 0.05) on the MTJ chip simulator (`gcnet/mtj.py`) as well as under abstract weight noise. **The success tolerance is not frozen.** So we report the median miss and the % of flights under 710k km (the proposed, unfrozen per-flight tolerance from `2026-12-12-tolerance-open-item.md`).

## Short answer

1. **Time margin (feeds mema's open margin decision and the RQ2 tolerance map).**
   - With plain float refinement, a 5% or 10% time margin does **not** make the net tolerate weight noise better. The margin nets also never learned to use their spare thrust.
   - With **chip-aware 8-bit training**, a 10% time margin helps a lot on an ideal 8-bit chip. T×1.10 gives a **280k km median with 99% of flights under 710k**. T×1.00, trained the same way, gives 682k km and 52%. T×1.05 gives 529k km and 64%.
   - The margin does **not** help against random per-weight error (device spread / read noise). Every chip-aware net, with or without margin, collapses at 0.1 LSB of random error. Every net also fails the realistic "mitigated" chip (spread 1%, read noise 0.5%, DAC 10, ADC 12).
2. **Flat-net training (RQ2 enabler, baseline for RQ5).**
   - Noise injection, adaptive SAM (ASAM) and an open-loop noise-consistency penalty were each run for 100–120 refinement steps on big refined2. **None of them helped**: the noise curves are unchanged within noise.
   - Chip-aware 8-bit training (`15_hw_refine.py`, the existing stage 2c) is the only thing that works. On the CPU it took the ideal 8-bit chip from 72M km to 626k km (59% under 710k) in 300 steps (9 min).
   - The chip-aware net is co-adapted to its exact rounding pattern:
     - 0.1 LSB of random error breaks it;
     - giving any single hidden layer *more* bits (10 or 12) also breaks it.
   - So the hard part of RQ2 is random device error, not quantisation.
3. **Recommendation.**
   - Don't adopt flatness tricks.
   - Keep chip-aware training with device spread in the loop (running on win-4050) as the main route.
   - Treat the time margin as a **secondary lever that helps quantisation only**. It is worth a decision once the spread-aware GPU runs show whether random error can be trained out. If mema wants it now, T×1.10 (12% thrust margin) is the setting that showed a clear effect, and T×1.05 did not.

## 1. Setup

- **Reference net:** `checkpoints/gcnet_big_refined2.pt`. Same 500 held-out starts as `runs/baseline` (eval seed 0, regenerated here as `runs/cloud_t100`). Clean: 135k km median, 100% under 710k (matches the 134.5k in `2026-12-12-big-run.md`).
- **Noise conditions** (`scripts/21_robust_eval.py`). Each flight gets its own noise draw, so the flight statistics equal flying many chips once each. Biases are kept exact.
  - `mult s`: W(1 + s z), the "0.1% weight noise" of the earlier pilot.
  - `lsb s`: W + s · (per-column 8-bit step) · z. This is the scale of quantisation and device-spread errors on the chip.
  - `q8`: 8-bit per-column weights. This equals the ideal 8-bit MTJ chip; checked against `mtj.py`, where `chip_ideal8` matches `q8` to within 1–2%.
  - `q8_lsb s`: q8 plus random error of s LSB.
- **Chip conditions** (`mtj.py`, 4 chips × 100 flights):
  - `chip_mitig`: TMR 150%, spread 1%, read noise 0.5%, 8-bit weights, DAC 10 bits, ADC 12 bits with per-column range. This is the cheap-mitigation combo from `2026-12-12-mtj-mitigations.md`.
  - `chip_spec`: the `MTJConfig` defaults (spread 5%, read noise 1%, DAC 7, ADC 9).
- Raw CSVs are in `docs/review/artifacts/2026-12-13-robustness/`. Figures are `figures/2026-12-13-robustness-noise.png` (% under 710k) and `figures/2026-12-13-robustness-median.png` (median miss).

## 2. Reference net: how fragile is it?

| Condition | Median miss | % < 710k |
|---|---|---|
| float | 135k km | 100% |
| mult 0.01% | 224k | 95.6% |
| mult 0.03% | 595k | 57.0% |
| mult 0.1% | 1.97M | 17.0% |
| lsb 0.25 | 14.7M | 1.8% |
| lsb 1 | 74M | 0.2% |
| 8-bit (q8) | 72.6M | 0% |
| ideal 8-bit chip (mtj.py) | 72.3M | 0% |
| mitigated chip | 54M | 0% |
| spec-default chip | 43M | 0% |

A quarter of an 8-bit step of random error is already as bad as 1.5% multiplicative noise. The damage comes from the many small weights, which get large relative errors.

**Per-layer precision** (`scripts/23_layer_precision.py`, 200 flights): putting only one layer at 8 bits, with the others in float, already fails for every layer. Second hidden layer (layer 2) at 8 bits gives 41M km, layer 0 21M, layer 1 13M, output layer 2.0M. At 12 bits, layers 0 and 3 recover (80% and 75% under 710k), but layer 2 still gives 3.3M km. **The second 128×128 hidden layer is the precision bottleneck.** This matters for RQ2: per-layer bit allocation, and which layer to make digital, if any.

## 3. Flat-net pilot (on big refined2)

Each method ran 100–120 Adam steps at 64 flights per step and dt 0.05, starting from big refined2. Start states came from the δ = 1e-3 bundle (2,800 train, 200 validation). The best step was kept by validation miss *under noise*. Code is in `gcnet/robust.py` (`flat_refine`) and `scripts/20_flat_pilot.py`.

| Net | float | mult 0.03% | mult 0.1% | lsb 0.25 | ideal 8-bit chip | mitigated chip |
|---|---|---|---|---|---|---|
| reference | 135k / 100% | 595k / 57% | 1.97M / 17% | 14.7M / 1.8% | 72M / 0% | 54M / 0% |
| noise injection (mult, ramp to 3e-4) | 301k / 99.6% | 671k / 53% | 1.98M / 17% | 14.7M / 1.2% | 72M / 0% | 53M / 0% |
| ASAM (ρ = 0.05) | 139k / 100% | 602k / 59% | 1.96M / 17% | 14.6M / 1.8% | 71M / 0% | 52M / 0% |
| consistency penalty (mult 3e-4, auto λ) | 135k / 100% | 592k / 57% | 1.96M / 17% | 14.7M / 1.8% | 72M / 0% | 53M / 0% |
| noise injection at chip scale (lsb 1, 120 steps) | val: clean 125k → 6.1M, noisy 61M → 54M | | | | | |
| **chip-aware 8-bit** (`15_hw_refine.py --standin fast --device-sigma 0 --dac-bits none --lr 3e-6`, 300 steps, 522 s) | 72M / 0% | ≈ 72M | ≈ 72M | 69M | **655k / 55%** (q8 on 500 flights: 626k / 59%) | 12.8M / 0.2% |
| chip-aware 8-bit + 0.25 LSB noise (150 more steps) | 49M | | | q8 + 0.25 LSB: 7.6M / 2.6% (was 71M) | 1.83M / 0% | 10.3M / 0.2% |

Entries are median miss / % under 710k.

What this says:
- The float flatness tricks change nothing measurable in these budgets. The landscape is too sharp: the earlier gradient check found the loss rising 10× for a 1e-3 step norm, and the chip errors are far larger than any flat region these methods can find in about 100 steps.
- Chip-aware training with the exact rounding in the loop works, and fast, even on the CPU. Pointer for win-4050: this was still improving at step 300.
- The chip-aware net is fragile in a specific way. It relies on its exact 8-bit rounding:

  | Change to the chip-aware 8-bit net | Median miss |
  |---|---|
  | none (exact 8-bit rounding) | 626k km |
  | + 0.1 LSB random error | 4–14M km (measured on the per-arm chip-aware nets in §4.3) |
  | + 0.25 LSB random error | 71M km |
  | layer 2 given 10 bits instead of 8 | 30M km |

  Training with 0.25 LSB of noise trades clean 8-bit accuracy (626k → 1.8M) for 10× better tolerance at 0.25 LSB, but it is still far from 710k.
- So **random device error is the real enemy** for RQ2, not quantisation. That is exactly what the win-4050 spread-aware runs (`--device-sigma`) are testing.

## 4. Time-margin pilot

### 4.1 How the margin was built

The expert is the time-optimal transfer for a slightly weaker engine, g · Γ. The real spacecraft still has Γ, so there is a thrust margin of 1 − g:
- T×1.05 needs g = 0.9298 (7% thrust margin);
- T×1.10 needs g = 0.8829 (12% thrust margin).

Nominals were found by continuation in g with the existing shooting method (residual < 4e-13). They are in `docs/review/artifacts/2026-12-13-margin-nominals.json`, from `scripts/18_margin_data.py --solve`.

Everything else is unchanged:
- BGOE bundles (6k trajectories per arm, δ = 1e-3 and 0.08, same seeds);
- autonomous 6-input policy;
- ZOH flights;
- each flight stops at its own (longer) T.

The expert replay check gives a 5.5 km median miss, so the physics is consistent.

The net (`gcnet/margin.py`, `MarginNet`) has a 4th output, a throttle τ = g + (1 − g) · tanh(o4), so it *can* use the spare thrust. It starts at τ = g.

**What did not work, so it is not repeated:**
- Fixed-time minimum-energy expert: single shooting from the saturated time-optimal guess did not converge (residual 4e-3 to 0.18).
- A free 3-vector output with MSE BC: it flew about 10× worse than the control arm, because a few-% thrust-magnitude error is fatal over 5 years.
- Nets trained from scratch on 6k trajectories: all arms land at 12–18M km, which is too weak to judge robustness. Logs are in `runs/cloud_margin/scratch_logs/` (local only).

### 4.2 Training budget (same for every arm)

- Warm start from big refined2 (body copied, throttle row zero).
- 60 epochs of BC fine-tuning (lr 1e-4).
- Line-search refinement until the step collapses.
- 150 Adam steps at lr 3e-7.
- The T×1.00 arm went through the same pipeline on the T×1.00 data.

### 4.3 Results

Each arm is flown on its own 500 held-out starts. Entries are median miss / % under 710k.

| Arm | float | mult 0.01% | mult 0.03% | mult 0.1% | lsb 0.25 | ideal 8-bit | mitigated chip |
|---|---|---|---|---|---|---|---|
| T×1.00 | 137k / 100% | 231k / 95% | 598k / 56% | 1.98M / 16% | 14.7M / 1.6% | 60M / 0% | 36M / 0% |
| T×1.05 | 503k / 68% | 801k / 43% | 1.98M / 19% | 5.6M / 5% | 41M / 0.6% | 42M / 0% | 65M / 0% |
| T×1.10 | 407k / 76% | 586k / 59% | 1.31M / 29% | 4.2M / 8% | 27M / 0.6% | 24M / 0% | 57M / 0% |

Relative to its own float miss, the margin arms degrade slightly less under noise: ×14 at 0.1% for T×1.00, ×11 for T×1.05 and ×10 for T×1.10. But they start 3–4× worse in float, so in absolute terms they are worse.

The learned throttle hardly moved: τ stayed within ±0.1–0.3% of g. So **in these runs the controller did not learn to use its margin for feedback.** Giving the throttle row its own Adam step (lr 1e-4) under 0.03% noise injection raised T×1.10 from 28% to 34% under 710k at that noise (validation), which is a small gain.

**Chip-aware 8-bit training per arm.** This is the same STE weights-only step as `15_hw_refine --standin fast`, here in `flat_refine(method="q8")`: 150 steps, lr 3e-6, throttle lr 1e-4. Held-out flights:

| Arm (chip-aware 8-bit, 150 steps) | ideal 8-bit chip (q8, 500 flights) | q8 + 0.1 LSB | mitigated chip |
|---|---|---|---|
| T×1.00 | 682k / 52% | 4.2M / 4.8% | 15M / 0.5% |
| T×1.05 (with throttle) | 529k / 64% | 13.8M / 2.8% | 51M / 0% |
| **T×1.10 (with throttle)** | **280k / 99.4%** | 9.5M / 3.2% | 79M / 0% |
| T×1.10 (no throttle, ablation) | 263k / 96.8% | 9.8M / 2.2% | 80M / 0% |

Then 150 more steps with 0.25 LSB random error in the loop (q8 + 0.25 LSB):
- T×1.00: 7.7M / 3.0%;
- T×1.10: 14.4M / 0%.

So the margin does not help against random error.

### 4.4 What the margin result means

- On the deterministic part of the chip (8-bit rounding), a 10% time margin makes chip-aware training land 2.4× closer. Nearly every flight arrives inside 710k.
- The throttle is not the reason (see the ablation). The likely reason is that the slower transfer gives a less precision-hungry policy that the rounding can fit. This is a guess and has not been tested.
- T×1.05 is only a little better than T×1.00. If the margin is adopted, the effect seems to need about 10%.
- On the random part of the chip (spread, read noise), the margin gives nothing in this pilot. Since a real chip always has random error, **the margin alone does not rescue the MTJ chip.**
- The open question is whether margin plus spread-aware training (the GPU runs) beats spread-aware training alone.

## 5. Caveats

- One seed, small data (6k trajectories per margin arm), short CPU runs (100–300 steps).
- The margin arms are warm-started from a net trained for T×1.00. Each margin arm is flown on its own start-state set (same generator and seeds, different nominal), so absolute misses across arms are not on identical starts.
- The validation sets used to pick the best step are separate from the 500 held-out flights reported here.
- "lsb" noise is an abstract stand-in for spread, not the `mtj.py` spread model. The `chip_mitig` and `chip_spec` columns are the physical check.
- Nothing here changes `config.py` defaults, the reference net, or any locked decision.

## 6. Suggested next steps (mema's call)

1. Let the win-4050 spread-aware chip-aware runs finish. They answer whether random error can be trained out.
2. If they get anywhere near 710k: rerun them on a T×1.10 arm. This is a GPU run of about 1 h with the scripts above: `18_margin_data.py` and `19_margin_pilot.py --warm`, then `15_hw_refine` with MarginNet support, which needs a small patch. That decides the margin question for RQ2.
3. RQ2 tolerance map: add per-layer bit allocation (layer 2 needs the most bits) as an axis, since the per-layer check shows a clear bottleneck.
4. Drop float flatness tricks (noise injection, SAM, Lipschitz-style penalties) from the plan, at least at this budget.

## Files

- Code:
  - `gcnet/margin.py`: margin expert, BGOE, MarginNet, BC.
  - `gcnet/robust.py`: per-flight noisy policy, fake-quant, STE, `flat_refine`.
  - `scripts/18_margin_data.py`: `--solve` plus data generation.
  - `scripts/19_margin_pilot.py`: per-arm BC, refinement and `--polish`.
  - `scripts/20_flat_pilot.py`
  - `scripts/21_robust_eval.py`
  - `scripts/22_plot_robust.py`
  - `scripts/23_layer_precision.py`
- Results: `docs/review/artifacts/2026-12-13-robustness/*.csv`, `layer_sensitivity.txt`, and `docs/review/artifacts/2026-12-13-margin-nominals.json`.
- Run checkpoints stay local in `code/runs/` (git-ignored). None were promoted to `checkpoints/`.
- Timings (4-core cloud CPU, 1 thread per job, 4–6 jobs at once):
  - margin data: about 3 min per arm (6k + 1k trajectories, 4 workers);
  - BC fine-tune: 60 epochs in about 5 min;
  - line-search refinement: 2–10 min;
  - Adam polish: 150 steps in 6–7 min;
  - `flat_refine`: 5–12 s per step (per-flight weights via bmm);
  - `15_hw_refine --standin fast`: about 1.7 s per step at 64 flights;
  - full `21_robust_eval` per net: about 8 min.
