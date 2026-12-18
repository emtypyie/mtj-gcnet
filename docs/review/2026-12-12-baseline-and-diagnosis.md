# Baseline run + closed-loop diagnosis — review log (12 Dec 2026)

Run on: the author's laptop. Status: **working notes for review**, results are
preliminary. Everything here was measured on this machine; no numbers are copied from the
paper. Hardware: RTX 4050 Laptop GPU (6 GB), i5-13420H (8C/12T), 15.6 GB RAM, Windows,
Python 3.13.13, torch 2.14.1+cu126.

This note records what changed in this session, what improved, what is still open, and the
artifacts saved for later. The canonical parameter/result table stays in
`docs/gap-F-reference.md`; this is the human-readable review version with figures.

---

## 1. TL;DR

- Rebuilt the environment on Python 3.13 (the system Python is 3.14, which torch does not
  support). `scripts/check_env.py` reports **ALL GOOD**, costate residual 8.7e-11.
- Re-ran the whole ideal pipeline at full size: 20k expert trajectories, 2M training pairs,
  **416 epochs** (LR schedule exhausted) in 572 s on the GPU, held-out **open-loop loss
  4.29e-5**.
- **60 → 416 epochs cut the closed-loop miss from 33M km to 2.2M km (`continuous`) / 3.6M km
  (`zoh`).** Most of the earlier "33 million km" gap was **under-training**, not a code bug.
- The residual 2–4M km is a **systematic endgame accumulation**: flights pass within a
  median 535k km (`continuous`) / 909k km (`zoh`) of the target and then drift. Flown states
  drift only 1.6–2.2× beyond the training set's own nearest-neighbour scale.
- **RQ1 early signal:** per-flight open-loop loss barely predicts closed-loop error
  (Spearman 0.11 `continuous` / 0.14 `zoh`, p < 0.02). Supports the RQ1 premise.
- Weights saved to `code/checkpoints/gcnet_ideal.pt` (34,307 params, 138 KB). Figures in
  `docs/review/figures/`, raw summaries in `docs/review/artifacts/`.
- Neural-ODE refinement (step 5, already in the repo) was launched on the GPU. It is much
  slower than expected with the default line search — see §7.

---

## 2. Environment / setup decisions

- The repo had no virtualenv and the default interpreter is Python 3.14, for which no torch
  wheel exists yet. Created `.venv` with `py -3.13` and installed `torch 2.14.1+cu126` from
  the CUDA 12.6 index plus `numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, tqdm 4.70.1,
  cma 4.6.0`.
- `check_env.py`: CUDA available, RTX 4050 Laptop GPU, ~4.9 TFLOP/s fp32; physics self-test
  costate residual **8.7e-11**; prints `ALL GOOD`.
- **Worker limit found the hard way.** With `--workers 12` the data generator died with
  `The paging file is too small for this operation to complete` (Windows
  `ERROR_COMMITMENT_LIMIT`) while loading scipy DLLs, because only ~2.9 GB RAM was free. The
  same run with **6 workers** completes cleanly. Use `--workers 6` on this laptop.
- No code changes were needed to run the pipeline; the commands in `README.md`
  worked once the interpreter and worker count were set.

---

## 3. Data generation

| Bundle | Trajectories | Time |
|---|---|---|
| δ = 1e-3 | 10,000 | 314.9 s |
| δ = 0.08 | 10,000 | 358.8 s |
| eval | 1,000 | 37.3 s |
| **total** | **21,000** | **711 s (~11.9 min)** |

All requested trajectories were kept (no failures). 2M training pairs. `runs/baseline/`.

---

## 4. Training (behavioural cloning)

Requested 500 epochs; it **stopped at 416** when the plateau schedule pushed the LR to
8e-9 (below the cutoff). 572 s total, **~1.4 s/epoch** on the 4050.

| Quantity | 60-epoch run (CPU) | 416-epoch run (GPU, this session) |
|---|---|---|
| held-out open-loop eval loss | 7.4e-4 | **4.29e-5** |
| best val (δ-mixed 80/20 split) | 0.0085 | **9.15e-4** |
| closed-loop `zoh` median miss | ~33.0M km | **3.58M km** |

![training curves](figures/training_curves.png)

Training was healthy: monotone decrease, no divergence, LR plateaued naturally. Note the
validation split mixes the 8% δ bundle, so its loss (9e-4) is higher than the held-out eval
loss (4.3e-5) on the narrow-bundle-dominant eval set — not a problem, just different splits.

---

## 5. Closed-loop flights (500 flights, RK4 dt = 0.01, no divergence)

| Mode | pos mean | pos median | pos p95 | vel mean | vel p95 |
|---|---|---|---|---|---|
| `continuous` | 2.19M km | **2.20M km** | 3.73M km | 222 m/s | 387 m/s |
| `zoh` (control_dt 0.05) | 3.58M km | **3.58M km** | 5.18M km | 318 m/s | 498 m/s |
| expert (same starts, same RK4) | 2.7 km | 2.7 km | 3.1 km | 5e-4 m/s | 9e-4 m/s |

The exact expert lands within ~3 km, so the integrator and the error definition are fine.
`zoh` is ~1.6× worse than `continuous`, expected from the ~2.9-day control hold.

---

## 6. Diagnosis of the residual (`scripts/06_diagnose.py`)

Output: `runs/baseline/diagnostics/` (figures copied into `docs/review/figures/`).

| Metric (median over 500) | `continuous` | `zoh` |
|---|---|---|
| closest approach to target | 535k km | 909k km |
| fraction within 10⁴ km | 0.0 | 0.0 |
| NN distance, flown states (std) | 4.20e-3 | 5.80e-3 |
| NN distance, expert states (std) | 2.59e-3 | 2.59e-3 |
| flown / expert NN ratio | **1.62×** | **2.24×** |
| Spearman(open-loop loss, closed-loop error) | 0.109 (p = 0.015) | 0.136 (p = 0.002) |

Reading:

- **Not a gross divergence or a toolbar bug.** Flights approach the target (535–909k km) and
  then drift away: an **endgame / error-accumulation** problem. Over a 5.39-yr transfer even a
  small per-step error integrates up.
- **Not mainly distribution shift.** Flown states are only 1.6–2.2× farther from the training
  data than the expert states are, which is the "wider δ / more data" regime, not a collapse.
- **RQ1:** open-loop loss explains almost none of the closed-loop error. Early, one-config
  support for "open-loop loss is a poor proxy" — exactly what RQ1 asks.

![open-loop vs closed-loop (zoh)](figures/scatter_zoh.png)
![closest approach (zoh)](figures/closest_approach_zoh.png)
![sample trajectories (zoh)](figures/sample_trajectories_zoh.png)
![NN distance (zoh)](figures/nn_distance_zoh.png)

---

## 7. Neural-ODE refinement (step 5) — launched, efficiency concern

The refinement stage (already merged in `4ed9e4e`) back-propagates the final-state loss
through our own batched RK4 (`closed_loop.fly_diff`). Launched on the 500-epoch net:

```
python scripts/05_refine.py --run baseline --iterations 100
pool=narrow (10,006 start states), mode=zoh, batch_flights=128, val_every=20
before refinement: val pos mean 3.557e6 km, median 3.553e6 km, vel mean 315.5 m/s
```

**It is much slower than the ~1–2 h estimate.** With the default `linesearch` optimizer the
loop evaluates *all four* trial step lengths every iteration (no early break), and each trial
is a fresh 3,400-step RK4 Python loop over 128 flights. That is ~5 forward integrations plus a
backward per iteration, so it is roughly **5× the cost of Adam** and, on this laptop, had not
logged its first (iter-20) validation after ~18 min. **Recommendation for the full run: use
Adam (`optimizer="adam"`, `lr ≈ 3e-7`, keep `grad_clip`) or add an early break to the line
search; both cut the per-iteration cost several-fold.** This is a performance fix, not a
correctness problem (the gradient was already finite-difference-checked in float64).

Pilot results will be appended here when it reaches validation
points; the weights will be saved to `code/checkpoints/gcnet_refined.pt`.

---

## 8. What this means for the plan (M1)

- The ideal network now **flies the transfer** in the loose sense (no divergence, closed-loop
  error down ~9× from the 60-epoch run), but **not to a tight tolerance** yet. The week-4
  success tolerance should be frozen **after** the refined network, not from pure BC.
- The measured residual is exactly what the approved Neural-ODE stage targets (optimise where
  the craft ends up, not per-step pointing). So the plan is unchanged, only re-ordered:
  finish/tune refinement first, then freeze tolerances, then MTJ (week 6), then the RQs.
- The nominal 5.392 yr vs the paper's 4.62 yr is still unresolved (our transfer is 17% longer,
  which mechanically gives more time for error accumulation). Non-blocking; every comparison
  uses our own expert.

---

## 9. Artifacts saved for later

| Path | What |
|---|---|
| `code/checkpoints/gcnet_ideal.pt` | BC network weights (34,307 params), sha256 `05c393c2…83ac92` |
| `code/checkpoints/README.md` | provenance of the checkpoint |
| `docs/review/artifacts/train_summary.json` | epochs, times, losses |
| `docs/review/artifacts/timing_data.json` | data-gen timings |
| `docs/review/artifacts/flight_summary_{continuous,zoh}.json` | closed-loop stats + expert check |
| `docs/review/artifacts/diagnose_summary.json` | closest approach, NN distance, Spearman |
| `docs/review/figures/training_curves.png` | loss + LR schedule |
| `docs/review/figures/*.png` | scatter, closest approach, trajectories, NN distance |

Reproduce:

```
# from code/, with .venv activated
python scripts/run_baseline.py --run baseline --workers 6
python scripts/06_diagnose.py --run baseline --model gcnet_ideal.pt --mode both --n 500
python scripts/07_make_report_figures.py --run baseline
```

---

## 10. Next steps

1. Re-run refinement with a cheaper optimizer (Adam or early-break line search); target a big
   drop from 3.56M km, then validate on the single nominal trajectory (paper: 1.24M →
   ~3,000 km).
2. Fly `gcnet_refined.pt` with `04_fly.py --mode zoh`, re-run `06_diagnose.py`, and **freeze
   the week-4 tolerances** from that result.
3. Keep the BC network as the second arm for RQ1/RQ2.
4. Then build the MTJ crossbar layer (week 6) and start RQ1/RQ2.
