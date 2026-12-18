# Refined net (stage 2b) + evolutionary fine-tuning (stage 3) — review log (12 Dec 2026)

Run on: the author's laptop. Status: **working notes for review**, results are
preliminary. Hardware: RTX 4050 Laptop GPU (6 GB), i5-13420H (8C/12T), Windows, Python
3.13.13, torch 2.14.1+cu126. All closed-loop flights are `zoh` at `dt = 0.01` over the 500
held-out starts unless stated; the exact-expert check is 2.7 km.

The canonical parameter table stays in `docs/gap-F-reference.md`; this note is the
human-readable comparison.

---

## 1. TL;DR

- **Stage 2b (Adam, dt 0.01):** `gcnet_refined2.pt` improves on stage 1 (`gcnet_refined.pt`).
  Flight median **644k → 582k km**, mean **739k → 673k km**, velocity median **68 → 60 m/s**.
  Closest approach **208k → 148k km**. This is the best net so far.
- **Stage 3 (evolution):** calibrated the step size (the old `sigma0 = 0.02` was ~10,000× too
  large), then ran CMA-ES over the 771 digital parameters and a Gaussian ES over all 34,307
  weights. **Neither beats the gradient-refined net.** CMA moved the validation mean by
  ~0.1 % and the flown mean by ~0.2 % (slightly worse); the ES made no improving step at all.
  A real but honest negative result for closed-loop, gradient-free tuning on the ideal net.
- **Next:** point evolution at a *flawed* chip (RQ5's actual target) rather than an already
  well-refined net, and/or feed it a larger fitness batch. Tolerances proposed below (not frozen).

---

## 2. Stage 2b: `gcnet_refined2.pt`

Adam (`lr` 3e-7), `dt` 0.01, batch 256, 300 iterations (best at 280), validation mean every 20
(confirmed from `runs/baseline/refine_summary.json`: optimizer adam, dt 0.01, iters 300,
batch 256). Ran **11,120 s (~3.1 h)** on the GPU. Split same as `refine.py` (500 held out).

| Net | val pos mean | val pos median | val vel mean |
|---|---|---|---|
| refined (stage 1) | 719k km | 587k km | 77 m/s |
| **refined2 (stage 2b)** | **646k km** | **505k km** | **67.8 m/s** |

Flight (`04_fly`, zoh, dt 0.01, 500 held-out):

| Net | pos mean | pos median | pos p95 | vel mean | vel median | vel p95 | diverged |
|---|---|---|---|---|---|---|---|
| BC `gcnet_ideal` | ~3.57M | 3.58M | — | ~315 | 315 | — | 0 |
| refined (stage 1) | 739k | 644k | 1.69M | 79 | 68 | 177 | 0 |
| **refined2** | **673k** | **582k** | **1.61M** | **70.9** | **59.6** | **163** | 0 |

sha256 `cdd70c54…638aeec`, 142,005 bytes.

Diagnosis (`06_diagnose`): closest-approach median **148k km** (stage 1 208k, BC 909k); flown
NN distance 2.04× expert; Spearman(open-loop, closed-loop) **0.02** (p 0.66) — open-loop loss
still does not predict closed-loop error.

---

## 3. Stage 3: evolution (`gcnet/evolve.py`, `scripts/11_evolve.py`)

### 3.1 Sigma calibration (`--calibrate`, 128 flights, 4 draws/sigma)

Baseline closed-loop loss 4.09e-5 (AU/VU²). Target band 1–10 %:

| sigma0 | Δloss |
|---|---|
| 1e-6 | −0.3 % |
| 3e-6 | −0.9 % |
| 1e-5 | +19.7 % |
| 3e-5 | +50.4 % |
| 1e-4 | +413 % |
| 3e-4 | +15,227 % |

`sigma0 = 5e-6` chosen (in band). The batched population policy (weights lifted to `(P, D)`,
layers as `torch.bmm`) matches `GCNet.forward` to **8.0e-7**.

### 3.2 Runs (init = `gcnet_refined2.pt`, popsize 32, 200 generations, fitness = 64 resampled
narrow-pool flights, validation mean/median every 10 generations)

| method | params | seconds | s/gen | best val pos mean | best val pos median |
|---|---|---|---|---|---|
| cma-es | 771 (biases + out) | 424 | 2.1 | 643.5k km (gen 60) | 514k km |
| es | 34,307 (all) | 532 | 2.7 | 644k km (gen 0 = init) | 506k km |

Flight of the saved nets (`zoh`, dt 0.01, 500 held-out):

| Net | pos mean | pos median | pos p95 | vel mean | vel median | vel p95 |
|---|---|---|---|---|---|---|
| **evolved (es = init weights)** | **673,298** | **581,644** | **1,614,376** | **70.88** | **59.55** | **163.5** |
| evolved (cma) | 674,862 | 590,837 | 1,578,808 | 70.94 | 60.88 | 164.2 |

The ES never found a candidate that beat the init on the validation mean, so
`gcnet_evolved_es.pt` is bit-identical to `gcnet_refined2.pt` (verified). The CMA found a
~0.1 % validation improvement at gen 60, but it does not transfer to the fresh 500-flight set
(mean 0.2 % worse, median 1.5 % worse). **Kept `gcnet_evolved.pt` = the ES copy (best flight),
noting it is the init weights; the CMA arm is the only one that moved.**

CMA diagnosis: closest 147.8k km, NN 2.04×, Spearman 0.02 (p 0.66) — same as refined2.

### 3.3 Reading it

At `sigma0 = 5e-6` the fitness signal over 64 flights is barely above its sampling noise:
`fit_min` per generation swings between 2.7e-5 and 4.9e-5 while the mean stays put. The
refined2 net is already at a closed-loop optimum for these inputs, so random perturbations
mostly average back out. Two cheap things to try before drawing an RQ5 conclusion: (1) a
larger fitness batch (128–256 flights) to cut noise, and (2) applying evolution to a *flawed*
(MTJ-perturbed) net, which is what RQ5 actually tests — there the landscape is not already
optimised.

---

## 4. Tolerances (proposed, NOT frozen)

Two times the best refined net's (refined2) 95th percentile, as a first proposal for mema:

- position: 2 × 1.614M km ≈ **3.2M km**
- velocity: 2 × 163.5 m/s ≈ **330 m/s**

These are proposals only; the week-4 freeze is still a separate decision.

---

## 5. Artifacts

- `code/checkpoints/gcnet_refined2.pt` (best net), `code/checkpoints/gcnet_evolved.pt` (= refined2 weights).
- `code/runs/baseline/gcnet_evolved_cma.pt`, `gcnet_evolved_es.pt`; `evolve_history.csv`,
  `evolve_summary.json`, `evolve_calibration.json`; `refine_history{,_stage1}.csv`,
  `refine_summary{,_stage1}.json`; `flight_*_gcnet_evolved_{cma,es}.json`; `diagnostics_*`.
- Code: `gcnet/evolve.py`, `scripts/11_evolve.py`; `EvolutionConfig` extended (§6 of the reference).

---

## 6. Review notes (12 Dec)

### 6.1 Nominal-trajectory check (`10_nominal_check.py`, run on a 4-core cloud CPU, dt 0.01)

Our nominal T = 5.392 yr vs the paper's 4.62 yr, so the absolute numbers are not directly comparable with 2404.16908 (paper: BC 1,241,662 km → refined 2,991 km).

| Checkpoint | `zoh` miss | `zoh` vel | `continuous` miss | `continuous` vel |
|---|---|---|---|---|
| BC `gcnet_ideal` | 3,475,204 km | 303.9 m/s | 2,147,806 km | 214.5 m/s |
| refined (stage 1) | 155,979 km | 32.2 m/s | 1,044,907 km | 76.0 m/s |
| **refined2** | **52,368 km** | **16.0 m/s** | 1,064,894 km | 97.7 m/s |
| BC refined on this one trajectory only (line search, stopped at iter 18) | 451,867 km | 86.4 m/s | 958,054 km | 107.4 m/s |

Readings:
- On the nominal trajectory, refined2 cuts the BC miss by 98.5% in `zoh` (paper: 99.8% on their nominal, continuous).
- **The refined nets are specialised to `zoh`.** In `continuous` mode they are about 2× better than BC, but 7–20× worse than in `zoh`, because refinement was done in `zoh`. That is fine for the MTJ study (all `zoh`), but the paper should state it. Do not compare against the paper's continuous numbers without a continuous-mode refinement.
- The single-trajectory refinement stopped at iter 18 with "learning rate exhausted". This is the same line-search step collapse that stalled stage 1. Use Adam (`--optimizer adam`) for that check. On CPU the Adam run did not finish within 15 min; run it on the GPU.

### 6.2 Evolution result: treat as "underpowered", not "negative"

- CMA-ES in 771 dimensions with 32 × 200 = 6,400 evaluations cannot adapt its covariance (the rank-μ learning rate is about 1/n²). In practice it is near-isotropic random search. Also, sigma0 = 5e-6 was calibrated by perturbing **all 34,307** weights; perturbing only 771 gives about 6.7× smaller total norm, so CMA's effective step was tiny. Recalibrate sigma on the 771-parameter target (probably about 3e-5).
- At 64 fitness flights the generation-to-generation noise (fit_min 2.7e-5 to 4.9e-5) is larger than the improvements being sought. Use 256+ flights per generation (common to all candidates, as now).
- So the fair statement is: "gradient-free tuning gave no gain on the ideal refined net at this budget". Its real test is RQ5, on a flawed chip.

### 6.3 Housekeeping
- The two scripts numbered 10 clashed: `10_plot_3d.py` was renamed to `12_plot_3d.py` (docs updated).
- §2 of this note says refined2 used `dt 0.05`, but the commit message and progress log say `dt 0.01`. The run time (about 37 s/step) suggests 0.01. Please confirm from `runs/baseline/refine_summary.json` and correct whichever is wrong.
  - **Resolved (12 Dec):** `refine_summary.json` confirms `optimizer=adam, dt=0.01, iterations=300, batch_flights=256`, best iter 280, 11,120 s, so the run was **dt 0.01** and §2 has been corrected.
