# Saved checkpoints

`code/runs/` is git-ignored, so trained weights are copied here as durable references.

## `gcnet_ideal.pt`

- **What:** behavioural-cloning G&CNET — 3 × 128 softplus MLP, 6 → 3 (unit thrust
  direction), cosine loss. **34,307 parameters**, ~138 KB.
- **Source run:** `code/runs/baseline/` (regenerate with `scripts/run_baseline.py --run
  baseline --workers 6`).
- **Training:** 2,000,000 (state, expert-action) pairs, warm-up then 416 epochs (the
  `ReduceLROnPlateau` schedule exhausted the LR), 572 s on an RTX 4050 Laptop GPU.
- **Held-out open-loop eval loss:** 4.29e-5.
- **Closed-loop (preliminary, 500 flights, dt 0.01, no divergence):** median final-position
  miss 2.20M km (`continuous`) / 3.58M km (`zoh`); velocity 222 / 315 m/s. Exact expert on
  the same starts: 2.7 km.
- **sha256:** `05c393c2f8e5783cff686dece2f9c2e414e2eb47896099c2ac8c1e2bf283ac92`

Load:

```python
import torch
from gcnet.model import GCNet
ck = torch.load("checkpoints/gcnet_ideal.pt", map_location="cpu")
model = GCNet(); model.load_state_dict(ck["state_dict"]); model.eval()
```

## `gcnet_refined_pilot.pt` (pilot, not converged)

- **What:** `gcnet_ideal.pt` after **40 steps** of Neural-ODE refinement (`05_refine.py`, early-break line search, `dt=0.05`, `zoh`, 128 flights/step, `narrow` pool). 137.7 s on a 4-core cloud CPU, about 3.2 s/step.
- **Held-out closed-loop (`04_fly.py --mode zoh`, 500 flights, dt 0.01, no divergence):**
  - median miss **742k km** (BC net: 3.56M km), mean 869k km, p95 1.78M km;
  - velocity median 92 m/s (BC net: 314 m/s).
- Almost all of the gain came in the first 10 steps; it then plateaued as the line-search step shrank. Treat it as a pilot only.
- **sha256:** `6710f960e51e881c0795e6f865e390fa21d3c46d39a1b3bd1144d5ca2a43a1fe`

## `gcnet_refined.pt` (stage 5, converged for these settings)

- **What:** `gcnet_ideal.pt` after Neural-ODE refinement (`05_refine.py`, early-break line search,
  `dt=0.05`, `zoh`, 512 flights/step, `narrow` pool). Same 34,307-parameter 3 × 128 softplus MLP.
- **Source run:** `code/runs/baseline/` (GPU, 12 Dec 2026). 2383 s (~40 min) on an RTX 4050 Laptop.
- **Stopping:** best at iter **180**; then it early-stopped ("learning rate exhausted", line-search
  step decayed to ~0). Not the full 1000 — it had plateaued after ~iter 100.
- **Validation during refinement (dt 0.05, 500 held-out):** pos mean **3.55M → 719k km** (−80%),
  median **3.54M → 587k km** (−83%), velocity mean **315 → 77 m/s** (−76%).
- **Final flight (`04_fly.py --mode zoh`, 500 held-out, dt 0.01, no divergence):** pos mean
  **739k km**, median **644k km**, p95 1.69M km; velocity mean **79 m/s** (median 68). Expert
  check on the same starts: 2.7 km.
- **Diagnosis (`06_diagnose.py`, `zoh`):** closest approach median **208k km** (BC: 909k km);
  flown-vs-expert neighbour distance 2.07× (BC: 2.2×); open-loop↔closed-loop Spearman **0.004**
  (p = 0.93), i.e. open-loop loss is not predictive of the closed-loop miss.
- **sha256:** `11f17bcbd9771271345e64e468a2e8b3d47b807f0a8c6b12358cd35d62dbc245`

## `gcnet_refined2.pt` (stage 2b, best net so far)

- **What:** `gcnet_refined.pt` after a second Neural-ODE pass at **dt 0.01** with Adam
  (`lr` 3e-7, 300 iterations, best at 280, batch 256, `narrow` pool). Same 34,307-parameter MLP.
- **Source run:** `code/runs/baseline/` (GPU, 12 Dec 2026). 11,120 s (~3.1 h) on an RTX 4050.
- **Validation (dt 0.05, 500 held-out):** pos mean **719k → 646k km**, median **587k → 505k km**,
  velocity mean **77 → 67.8 m/s**.
- **Final flight (`04_fly.py --mode zoh`, 500 held-out, dt 0.01, no divergence):** pos mean
  **673k km**, median **582k km**, p95 **1.61M km**; velocity mean **70.9 m/s** (median 59.6,
  p95 163). Expert check: 2.7 km.
- **Diagnosis (`06_diagnose.py`, `zoh`):** closest approach median **148k km** (stage 1: 208k,
  BC: 909k); flown-vs-expert neighbour distance 2.04×; open-loop↔closed-loop Spearman **0.02**
  (p = 0.66).
- **sha256:** `cdd70c54e12ff399d91b55407ffa60d547626ef0bed7a468470142df0638aeec`

## `gcnet_evolved.pt` (stage 3; equals `gcnet_refined2.pt` weights)

- **What:** output of `scripts/11_evolve.py` (stage 3, closed-loop evolutionary fine-tuning).
  The ES arm never beat the init on validation, so this file's **weights are bit-identical to
  `gcnet_refined2.pt`**; only the surrounding metadata differs. CMA-ES (771 digital params)
  moved the validation mean ~0.1 % but was ~0.2 % worse on the fresh 500-flight set.
- **Flight:** mean 673k km / median 582k km, i.e. the refined2 line.
- **Conclusion:** at `sigma0 = 5e-6` and 64 fitness flights, gradient-free tuning does not
  improve an already-refined net. RQ5 should target a flawed chip and a larger fitness batch.
- See `docs/review/2026-12-12-refinement2-and-evolution.md`.
- **sha256:** `e5f3274420c2ae5dda07b7078498d3f096247b6cfe9c1019c391dc4df15b2de0`

## `big` run — 100k trajectories, endgame-dense (candidate new best)

- **Data:** 100k trajectories (50k at δ=1e-3 + 50k at δ=0.08) plus `--n-endgame 50` extra
  samples inside the last 5 % of each, and a 1k held-out eval set that is **bit-identical to
  `baseline`'s** (same `x_start`, `T64`, `lam_start`). Generated in 3671 s (1747 + 1895 + 29)
  with 6 workers. Source run: `code/runs/big/` (GPU, 12 Dec 2026).
- **`gcnet_big_ideal.pt`** — behavioural cloning, 500 epochs, 15M pairs, **5335 s** on the RTX
  4050. Held-out open-loop eval loss **2.69e-6** (baseline BC: 4.29e-5). Validation closed-loop
  (dt 0.05, 500 held-out): **~1.53M km median** before refinement (baseline BC: 3.54M).
- **`gcnet_big_refined.pt`** — stage 2, early-break line search, `dt=0.05`, batch 512, `zoh`.
  Converged fast: best val at iter 20, "learning rate exhausted" at iter 40 (**683 s**).
  Val **1.63e5 km mean / 1.47e5 median**, velocity 14.7 m/s.
- **`gcnet_big_refined2.pt`** — stage 2b, Adam `lr` 3e-7, **dt 0.01**, 300 iterations (best at
  260), batch 256, **9889 s (~2.75 h)**. Val best **1.571e5 km mean / 1.41e5 median**,
  velocity 13.9 m/s (vs baseline refined2 val 646k / 505k).
- **Final 500-flight closed-loop (`04_fly.py --mode zoh`, dt 0.01, same 500 eval starts), 0 diverged:**
  - `gcnet_big_ideal` (BC): mean 1.542M km, median 1.550M km, p95 1.812M km; vel 117.7 m/s.
  - `gcnet_big_refined` (stage 2): mean **159.3k km**, median **137.9k km**, p95 361.9k km; vel 13.8 m/s.
  - `gcnet_big_refined2` (stage 2b): mean **150.5k km**, median **134.5k km**, p95 354.3k km; vel 13.1 m/s.
  - Expert check on the same starts: 2.71 km. Baseline refined2 on these starts: 673k mean / 582k median / 1.61M p95, 70.9 m/s — so the `big` net is **~4.3× better** in position and **~5.4×** in velocity.
- **Diagnosis (`06_diagnose.py`, `zoh`, `gcnet_big_refined2`):** closest-approach median **25.6k km**
  (baseline refined2: 148k); flown-vs-expert neighbour distance 1.81×; open-loop↔closed-loop
  Spearman **-0.02** (p = 0.70), still not predictive.
- **sha256:** ideal `f0190841652d7562a0c3f4954c3eefb78e9d1050f020c39834bec3e7e1c968b6`,
  refined `6877c14fb1a72d5d44d33b243156ce479af2c0f1dbac676b85492a16d0f87cc4`,
  refined2 `39259c3fe05e8bb2b4682e340c3f7b632bd2389659850f5d5064193e1b292949`.

**`gcnet_big_refined2.pt` is the new best net** (150.5k mean / 134.5k median km, 13.1 m/s) and
supersedes the baseline `gcnet_refined2.pt` (673k / 582k km, 70.9 m/s) on the identical eval
starts. It is proposed as the deployed net for the MTJ sweeps (RQ2–RQ5); `gcnet_refined2.pt` and
`gcnet_evolved.pt` stay as the baseline line. See `docs/review/2026-12-12-big-run.md`,
`docs/review/2026-12-12-baseline-and-diagnosis.md`,
`docs/review/2026-12-12-refinement2-and-evolution.md`, and `docs/paper/figures/`.

## Chip-aware nets (stage 2c, `hw_refine.py`)

> **⚠ These checkpoints are not float nets.** Straight-through-estimator training lets the
> latent float weights drift while only the *quantized* weights learn to behave. Flown in float
> (`04_fly.py`) they miss by ~63M km; that number is meaningless. **Judge them only through
> `14_mtj_sweep.py` with the matching quantizer.** See
> `docs/review/2026-12-13-mtj-hw-refine-overnight.md`.

### `gcnet_big_hw_w8.pt` — chip-aware, 8-bit weights only

- **What:** `gcnet_big_refined2.pt` after `15_hw_refine.py --standin fast` (8-bit weights, ideal
  DAC/ADC, no spread/noise), init `gcnet_big_refined2.pt`, lr 3e-6. Best fast-stand-in val at
  iter 80; 1591 s on the RTX 4050.
- **Full sim, ideal 8-bit chip** (`14_mtj_sweep.py`, deterministic, 3 chips × 100): median
  **1.365M km**, p95 2.26M, velocity 117 m/s, 0 diverged (untrained net force-quantized to 8 bit:
  ~72M). Does **not** meet the frozen 300k tolerance; it is the non-margin comparison arm.
- **sha256:** `0de44667fcc7fa45b12020341577230c94844dd2be1c9ffa0a51bbae40416c97`

### `gcnet_big_hw_combo.pt` — chip-aware, DAC10/ADC12/column + spread

- **What:** `gcnet_big_hw_w8.pt` after `15_hw_refine.py --standin exact` with DAC 10, ADC 12,
  per-column ADC range, device sigma 0.01, read noise 0.005, lr 3e-6. Best exact val **55.4M km**
  at **iter 130** (then oscillated; a halved-lr resume plateaued ~61M and never beat it). This
  checkpoint is the **iter-130 snapshot restored as the best**; the overnight run stopped early.
- **Full sim** (`14_mtj_sweep.py`, DAC10/ADC12/column/rn 0.005, 5 chips × 100): median miss
  7.0M km (sigma 0) / 32M (sigma 0.01) / 44M (sigma 0.02), per-chip 6M–107M. Limited result —
  device spread dominates and the exact-stand-in optimisation did not converge.
- **sha256:** `1c9ce398599bb38951038a91930cf588b11080f0a5ffd6eb6eb8dc5d5be26dab`

### `gcnet_m110_hw_w8.pt` - T x 1.10 margin, chip-aware, 8-bit weights only

- **What:** the T x 1.10 time-margin net (`runs/cloud_margin/arm1.10_warm/polished.pt`,
  g = 0.882939) after `15_hw_refine.py --standin fast` (8-bit weights, ideal DAC/ADC, no
  spread/noise), 300 iters, lr 3e-6, best fast-stand-in val at iter 100 (135.3k / 132.1k km,
  down from 28.2M). `kind = MarginNet` (4 outputs, `g` buffer). Judge only through
  `14_mtj_sweep.py` / `27_chip_finetune.py`; the latent float weights are an STE artefact.
- **Full sim, ideal 8-bit chip** (`14_mtj_sweep.py --margin 0.882939 --tol-km 300000`,
  deterministic, 5 chips x 100 on `runs/big_m110`): median **136.8k km**, p95 167k, velocity
  46.7 m/s, 0 diverged, **100% of flights under the frozen 300k gate**. Device spread is fatal:
  sigma 0.5% -> 16% arrived, sigma >= 1% -> 0%.
- **sha256:** `6c68844c5b97b763b990113af3911efe5a4face6f2c67f4c7b7cdb2b2c2f8096`
