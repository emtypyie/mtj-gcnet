# Gap F Reference: Every Weight, Layer and Simulation Parameter

*Written 11 Dec 2026 for the locked-in study (gap-F-lock-in.md, gap-F-study-plan.md). The code lives in `code/` and **every default below is defined in `code/gcnet/config.py`** (dynamics constants are in `code/gcnet/dynamics.py`). If this document and the code ever disagree, the code wins. Please fix this document when that happens.*

Source tags:
- **[P]** a published paper, cited inline
- **[C]** our own choice, changeable
- **[D]** derived from other values

---

## 1. The spacecraft problem (dynamics)

**Problem:** a time-optimal low-thrust transfer from the asteroid belt to a rendezvous with a circular orbit of radius R, written in a frame that rotates with that orbit. The source is Origer & Izzo, https://arxiv.org/abs/2404.16908, Eq. 1–5 and Table 1.

### 1.1 Units (all simulation numbers are non-dimensional)

| Quantity | Value | Tag |
|---|---|---|
| Length unit | 1 AU = 1.495978707 × 10¹¹ m | [C] |
| Sun's gravitational parameter μ | 1.32712440018 × 10²⁰ m³/s² (μ = 1 in sim units) | standard value |
| Time unit TU = √(AU³/μ) | 5.0226 × 10⁶ s = **58.13 days** | [D] |
| Velocity unit VU = AU/TU | **29.78 km/s** | [D] |
| Acceleration unit | 5.93 × 10⁻³ m/s² | [D] |

### 1.2 Problem constants

| Name in code | Meaning | Value | Tag |
|---|---|---|---|
| `R_TARGET` | Target orbit radius (the target sits at x = R, y = z = 0 in the rotating frame, at rest) | **1.3 AU** | [P] Table 1 (x_f = 1.3 AU) |
| `OMEGA` | Frame rotation rate √(μ/R³) | 0.67466 (sim units) | [P] Eq. 1, value [D] |
| `GAMMA` | Constant thrust acceleration | **0.1 mm/s²** = 0.016863 (sim units) | [P] Table 1 |
| `X0_NOM` | Nominal start position | (−1.1874388, −3.0578396, 0.3569406) AU | [P] Table 1 |
| | Nominal start velocity (rotating frame) | (−48.17, 18.30, 0.64) km/s | [P] Table 1 |
| `TOF_NOMINAL` | Paper's nominal time of flight | **4.62 years** = 29.03 sim units | [P] |

### 1.3 Equations used

- **Motion:** gravity, plus centrifugal and Coriolis terms, plus thrust Γ·t̂ (Eq. 1 of the paper).
- **Costates (adjoints):** λ̇ = −∂H/∂x. I derived these by hand, and the code checks them against a numerical derivative of H. `scripts/check_env.py` repeats that check every time it runs.
  - **The paper's printed Eq. 4 appears to have the opposite sign on the frame terms.** It's possibly a convention difference. We use the version that passes the numerical check.
- **Optimal control:** thrust direction t̂* = −λ_v / |λ_v| (Pontryagin).
- **Why the target is easy to reach backwards:** the target point is an equilibrium, because gravity and the frame forces cancel there. So the free-final-time condition H(t_f) = 0 is met by any final costate. That's what makes backward generation (Section 2) work.

### 1.4 Nominal solution (`code/gcnet/nominal_solution.json`)

`scripts/01_solve_nominal.py` searches for the final costate λ_f and flight time T that, integrated backwards, land exactly on the nominal start state. It tries many random starting guesses and keeps the **shortest** converged flight time. The value found is recorded in the json and in the run's README section. It finds 5.392 years, not the paper's 4.62. `scripts/17_check_nominal_tof.py` (global backward scan over final costates + exact polish, optional thrust sweep) checked this on 12 Dec 2026: no shorter extremal exists under the printed data. See `docs/review/2026-12-12-nominal-tof-check.md`.

---

## 2. Expert data (backward generation of optimal examples)

| Parameter (`DataConfig`) | Default | Meaning | Tag |
|---|---|---|---|
| `n_train_traj` | 20,000 | Training trajectories (paper: 400,000) | [C] study plan |
| `n_eval_traj` | 1,000 | Held-out trajectories | [P] |
| `n_samples` | 100 | State–action samples per trajectory, equally spaced in time | [P] |
| `deltas_train` | (0.001, 0.08) | Relative perturbation of the final costate, half the set each | [P] δ = 1‰ and 8% |
| `delta_eval` | 0.001 | Perturbation for the held-out set | [P] |
| `c_max` | 0.07 | Back-propagation time = (1 + U[0, c_max]) × T_nominal | [P] |
| integrator | DOP853, rtol 1e-10, atol 1e-12 | scipy | [C] (paper: heyoka at 1e-16) |
| filter | discard if r < 0.2 AU or r > 10 AU | removes trajectories that dive at the Sun or escape | [C] |

**Stored per trajectory** in `runs/<run>/data_*.npz`:

| Field | Contents |
|---|---|
| `states` | (100, 6), float32 |
| `dirs` | Optimal unit thrust direction, (100, 3) |
| `time_to_go` | Time remaining at each sample |
| `T` | Flight time |
| `x_start`, `T64` | Exact start state and flight time (float64), used to start the flights |
| `lam_start`, `lam_f` | Costates at the start and the end |

---

## 3. The network: every layer and weight

The architecture comes from Origer & Izzo (2404.16908) and 2405.18084. The code is `code/gcnet/model.py`.

| # | Layer | Weight shape | Weights | Biases | Activation after |
|---|---|---|---|---|---|
| 0 | Input standardisation (buffers `x_mean`, `x_std`, **not trained**) | 6 + 6 | — | — | — |
| 1 | Linear | 128 × 6 | 768 | 128 | softplus |
| 2 | Linear | 128 × 128 | 16,384 | 128 | softplus |
| 3 | Linear | 128 × 128 | 16,384 | 128 | softplus |
| 4 | Linear (output) | 3 × 128 | 384 | 3 | none, then divided by its length to give a unit vector |
| | **Total trainable** | | **33,920** | **387** | **34,307 parameters** (matches 2405.18084) |

- **Softplus:** log(1 + eˣ), with β = 1.
- **Initialisation:** PyTorch's default (Kaiming-uniform) [C].
- **Inputs:** the 6-D rotating-frame state (x, y, z, vx, vy, vz) in sim units, standardised with the training-set mean and standard deviation.
- **Output:** the 3-D unit thrust direction. Thrust magnitude is always Γ, because the transfer is time-optimal.

### Training (`TrainConfig`)

| Parameter | Default | Tag |
|---|---|---|
| Loss | mean(1 − cos(pred, expert)): the open-loop metric for RQ1 | [P] 2404.16908; Rudge 2509.02369 |
| Optimiser | Adam | [P] |
| `lr` | 5 × 10⁻⁵ (paper value, for an unstated batch size) | [P] |
| `batch_size` | 4096 | [C] (large batches use the GPU efficiently) |
| `lr_scale_with_batch` | True: lr × batch/256 = 8 × 10⁻⁴ at 4096 | [C] (standard linear-scaling rule; set False to use the raw paper value) |
| `epochs` | 500 | [P] |
| Plateau schedule | LR × 0.1 after 10 epochs with no validation improvement | [P] |
| `val_fraction` | 0.2 | [P] |
| Checkpoint | weights from the epoch with the best validation loss | [C] |

### How the weights map onto MTJ cells (week 6; my arithmetic)

- **Only the 33,920 weights go on the crossbar.** The 387 biases and the input standardisation stay in digital registers. That's also what makes the bias-refit fixes (RQ3, RQ5) possible.
- **Bit slices:** at 8-bit signed weights with one binary cell per bit, that's 271,360 bit-cells.
- **Differential encoding** (a positive and a negative column) doubles that to **542,720 cells**.
- **Per layer:** layers 2 and 3 each need a 128-row array, which is tiled into groups of `rows_per_read` for the ADC.

---

## 4. Closed-loop flight (`FlightConfig`, `code/gcnet/closed_loop.py`)

| Parameter | Default | Meaning | Tag |
|---|---|---|---|
| `n_flights` | 500 | Start states from the held-out set | [P] "batch of 500" |
| `dt` | 0.01 sim units (≈ 0.58 days) | RK4 step | [C] |
| `mode` | `continuous` | Network called at every RK4 stage (what the paper does) | [P] Eq. 21 |
| | `zoh` | Network called every `control_dt`, output held in between (what real hardware would do). **Use this for MTJ runs** | [C] study plan |
| `control_dt` | 0.05 (≈ 2.9 days) | ZOH control interval. Freeze it in week 4 | [C] |
| Stop time | each flight's own optimal T | | [C] |
| Outputs | final position error (km), final velocity error (m/s), divergence flag | | [P] metric |
| `tol_pos_km`, `tol_vel_ms` | **unset until week 4**: set to 2× the ideal network's 95th-percentile error, then frozen | success threshold | [C] study plan |

### 4.1 Stage 2: Neural-ODE refinement (`RefineConfig`, `code/gcnet/refine.py`, `scripts/05_refine.py`)

Approved by mema on 11 Dec 2026 (see `docs/gap-F-refinement-proposal.md`). The behaviour-cloned network is flown in closed loop. The squared final-state error at each flight's optimal T (Eq. 17 of 2404.16908) is then back-propagated through the whole RK4 flight into the weights. The paper does not give a batch size, iteration count or learning rate, so every value below is ours. Tag key: [P] = from the paper, [C] = our choice, [M] = measured.

| Parameter | Default | Meaning | Tag |
|---|---|---|---|
| `pool` | `narrow` | Start states from the δ = 1e-3 training bundle only (about 10k); `all` adds the δ = 0.08 bundle | [C] |
| `mode`, `dt` | `zoh`, 0.05 | Refine in the mode used on hardware. dt = control_dt gives one RK4 step per hold; the expert miss at dt 0.05 is about 1.7k km (vs 2.7 km at 0.01). Drop to 0.01 once the miss nears about 1e4 km | [C]/[M] |
| `iterations` | 1000 | Gradient steps | [C] |
| `batch_flights` | 512 | Start states per step (GPU; about 1.6 GB of activations at dt 0.05). Use 128 on CPU | [C] |
| `optimizer` | `linesearch` | Normalised gradient step + early-break line search on the same batch: try α, then 2α if α helped, otherwise α/2, α/4, α/8 (the paper mentions line search or Adam). `adam` is also available | [P]/[C] |
| `ls_step0` | 1e-4 | First line-search step (norm of the whole-parameter step) | [M] |
| `lr` (Adam) | 3e-7 | Must stay tiny, see the note below | [M] |
| `grad_clip` | 1.0 | Global gradient-norm clip (Adam only) | [C] |
| `w_pos`, `w_vel` | 1, 1 | Loss weights on non-dimensional position (AU) and velocity (VU) error | [P] Eq. 17 unweighted |
| `n_val`, `val_every` | 500, 20 | Validation flights split off the pool; the best model by mean position error is kept | [C] |

**Step-size note (gradient check, 11 Dec):**
- On 32 eval flights (float64) the analytic gradient matches finite differences for steps up to about 1e-5 in parameter norm.
- The loss still falls at a step of 1e-4, but rises about 10× at 1e-3.
- Adam at lr 1e-5 moves about 2e-3 in norm per step (34k parameters), and it made the miss *worse* (37M → 60M km in 10 steps). At lr 3e-7 it improves.

**Integrator check:** `04_fly.py` also flies the *expert*, meaning the exact optimal control computed from the costates, with the same RK4 step. On the test run the expert reached the target to **about 3 km and 0.0005 m/s** at dt = 0.01. So integrator error is negligible next to network error.

---

## 5. MTJ crossbar model (`MTJConfig`; implemented in `code/gcnet/mtj.py`, swept with `scripts/14_mtj_sweep.py`)

Implementation notes: weights get one scale per output column (applied digitally after the ADC; per-layer scale was 12x worse open-loop). The first layer's DAC is signed; hidden layers use a unipolar DAC because softplus outputs are never negative. Biases and input standardisation are digital and exact. Pilot results: `docs/review/2026-12-12-mtj-layer-pilot.md` (refined2 needs ~14-bit weights; 8-bit alone gives a 17M km median miss).

| Parameter | Default | Sweep | Source |
|---|---|---|---|
| `r_p_ohm` | 6 kΩ | fixed | Maps #1, #6 |
| `tmr` | 150% | **50, 70, 100, 150, 200%** | ≥ 150% commercially (Wu 2001.05463); low-TMR designs < 100% |
| `device_sigma` | 5% log-normal on R_P and R_AP | 0–10% | 2309.09797 |
| `read_noise` | 1% of cell current, Gaussian per read | 0.5–3% | stand-in from Rudge's RRAM/PCM numbers |
| `weight_bits` | 8 (signed, bit-sliced) | — | Rudge: 8 slices |
| `encoding` | differential | or reference column | gap E Part E-2 |
| `subtract_before_adc` | True (analog) | or after the ADC (digital) | study plan 3.1 |
| `dac_bits` | 7 | fixed | Rudge 2509.02369 |
| `adc_bits` | 9 | **4–9** | Rudge |
| `rows_per_read` | 32 | **16, 32, 64, 128** | Map #5 |
| `adc_clip_percentile` | 99.9% of column current, calibrated at 25 °C | fixed | [C] |
| `n_chips` | 20 random "chips" per setting | — | [C] |

### Write errors (RQ3; values from gap E Part E-4)

| Parameter | Default | Sweep |
|---|---|---|
| `wer_mean` (average flip rate, realised after write-verify) | 0 for RQ1/RQ2 | 10⁻⁷, 10⁻⁶, 10⁻⁵, 10⁻⁴ (lowered 12 Dec with mema's OK; sources in `docs/gap-E-error-model.md`) |
| `wer_ratio` = p(AP→P)/p(P→AP) | 1 | 0.01, 0.1, 1, 10, 100 (Ray 2604.22574 ≈ 30; Le 2025 ≈ 1/100) |
| `wer_lognormal_sigma` | 0.5 | per-cell spread (Imamura 2209.13828) |
| `programming` | reset_then_write | or overwrite; with `wer_model=gapE` also reset_ap_then_write, iid (symmetric M0 baseline) |
| `wer_model` | basic | gapE = full gap E model in `code/gcnet/mtj_errors.py` (see `docs/gap-E-error-model.md`) |
| `write_verify_retries` (gapE) | 0 | with `ber_match=none`: raw per-pulse rate p becomes p^(retries+1) |
| `ber_match` (gapE) | exact | exact = same flip count as the target on the actual weight map; expected; none (then `wer_mean` = p(P→AP)) |
| `overwrite_prev_p` (gapE) | 0.5 | probability a cell held P before an overwrite |
| `backhop_frac` (gapE) | 0 | 0.001–0.05 (Devolder 2006.05108; Yuan DATE 2023) |
| `backhop_floor` (gapE) | 0.015 | error floor of back-hopping cells |
| `backhop_dir` (gapE) | P->AP | write direction that has the floor |
| `read_disturb_p` (gapE) | 0 | 10⁻⁶–10⁻³ per cell per read (one read = one network call) |
| `read_disturb_dir` (gapE) | AP->P | STT AP->P, SOT P->AP (Cho & Gupta 2306.05219) |
| `protect_top_slices` (gapE, 13 Dec) | 0 | k = 0, 1, 2, 3: the write-error rate on the k most significant magnitude slices is multiplied by `protect_factor`. With `ber_match=exact` the realised flip count is unchanged, so flips move below the protected slices instead of disappearing. Cell cost = k/(weight_bits−1) for differential, k/weight_bits for reference: 15.4 % at 14 bits, k = 2 |
| `protect_factor` (gapE, 13 Dec) | 0.0 | 0.0 = perfect extra verify / redundant copy on those slices; 0.1 = one extra write-verify on a ~10⁻² raw rate; 1.0 = no protection (bit-identical to k = 0) |

Note (smoke tests, 12 Dec, toy 40-flight eval set, 14-bit, ideal ADC/DAC): 10⁻³ gives ~10⁸ km; 10⁻⁴ gives 3–8 × 10⁷ km on every chip; 10⁻⁵ breaks 4 of 12 chips; at 10⁻⁶ a single flip broke 1 chip. Preliminary; see `docs/gap-E-error-model.md`.

### Temperature (RQ4)

| Parameter | Default | Sweep |
|---|---|---|
| `temp_c` | 25 °C | 25, 50, 75, 100, 125 °C |
| `tmr_scale_at_125c` | 0.7 (TMR falls linearly to 70% of its room-temperature value; R_P constant) | 2309.09797; Wu 2001.05463 |
| `recalibrate_adc` | False | True as the "cheap fix" arm |

---

## 6. RQ5: evolutionary fine-tuning (`EvolutionConfig`, implemented `gcnet/evolve.py` + `scripts/11_evolve.py`)

| Parameter | Default | Meaning |
|---|---|---|
| `method` | cma-es | `cma` package over a parameter subset, or `es` = antithetic Gaussian ES over all weights |
| `target` | biases+output | cma-es subset only: all biases + output-layer weights (~771 params). `all` evolves every weight |
| `popsize` | 32 | candidates per generation |
| `generations` | 200 | |
| `sigma0` | 5e-6 | per-parameter noise std / CMA step, set from the calibration below |
| `n_fitness_flights` | 64 | closed-loop flights per fitness eval, resampled from the narrow pool each generation |
| `n_val` | 500 | held-out flights; split uses the same logic as `refine.py` |
| `val_every` | 10 | validate the current mean and best candidate every N generations |
| `dt` / `mode` | 0.05 / zoh | fitness flights; final flights still use `04_fly.py` at dt 0.01 |
| `pool` | narrow | start states (δ = 1e-3 bundle) |
| `es_lr` | 3e-7 | Adam lr on the ES mean (total step norm ~5e-5, under the ~1e-4 stability limit) |
| `seed` | 0 | |

Fitness is the squared final-state loss (Eq. 17) of the batched closed-loop flight. The population is flown as one batch by lifting the parameters to a `(P, D)` tensor and replacing each layer with `torch.bmm`; `verify_batched()` checks this against `GCNet.forward` (measured max|diff| 8.0e-7). The script prints seconds per generation.

**Sigma calibration (`--calibrate`, 128 flights, 4 draws/sigma, `gcnet_refined2.pt`).** Baseline loss 4.09e-5. Targets a 1-10 % loss change, small enough to stay in the linear regime:

| sigma0 | Δloss |
|---|---|
| 1e-6 | −0.3 % |
| 3e-6 | −0.9 % |
| 1e-5 | +19.7 % |
| 3e-5 | +50.4 % |
| 1e-4 | +413 % |
| 3e-4 | +15,227 % |

So the old default (0.02) was ~10,000× too large; `sigma0 = 5e-6` sits in the target band.

---

## 7. Sweep grids at a glance

| Study | Grid | Size (× 20 chips) |
|---|---|---|
| RQ1 + RQ2 | TMR {50, 70, 100, 150, 200}% × ADC {4–9} bits × rows {16, 32, 64, 128} | 120 settings → 2,400 runs (first pass at rows = 32: 600 runs) |
| RQ3 | flip rate {4 values} × ratio {5} × protocol {2} × encoding {2} | 80 settings → 1,600 runs |
| RQ4 | temperature {5} × recalibrate {2} (× task {2} if landing is added) | 10–20 settings |
| RQ5 | the worst chips from RQ2/RQ3, before and after evolution | ~20–40 runs |

---

## 8. Measured timings

**Refinement, short CPU test** (4 cores, ZOH, dt 0.01, 60-epoch BC net, `narrow` pool, 64 flights per step, 100 validation flights; 11 Dec 2026):

| Optimizer | Steps | Time | Val mean miss | Val median miss | Val mean velocity error |
|---|---|---|---|---|---|
| none (BC only) | 0 | | 37.4M km | 33.4M km | 3,738 m/s |
| Adam, lr 3e-7 | 40 | 731 s (≈ 6.4 s/step) | 29.9M km | 26.1M km | 3,440 m/s |
| Line search, α0 = 1e-4 | 20 | 231 s (≈ 11.6 s/step) | 27.0M km | 25.9M km | 3,250 m/s |
| Adam, lr 1e-5 (too big) | 10 | | 60.3M km (worse) | | |

- Both optimisers were still improving when they stopped. This is a pipeline check, not a converged result.

**Pilot on the 500-epoch weights** (12 Dec; early-break line search, dt 0.05, 128 flights/step, 4-core CPU, 40 steps, 138 s): held-out `zoh` (500 flights, dt 0.01) median miss 3.56M → **742k km**, mean 3.57M → 869k km, p95 1.78M km, velocity median 314 → 92 m/s. Most of the gain came within 10 steps, then it plateaued. Weights: `code/checkpoints/gcnet_refined_pilot.pt`.
- The cost is dominated by the ~3,400 sequential RK4 steps per flight, so the batch size hardly matters on CPU.

### 8.0 Earlier timings (this sandbox: 4 CPU cores, no GPU)

| Step | Size | Time |
|---|---|---|
| One expert trajectory (backward integration, 1 core) | 100 samples | ≈ 0.15 s |
| Expert data, 2 workers | 400 train + 100 eval trajectories | ≈ 30 s |
| Training, CPU | 40k pairs, 30 epochs | 17 s |
| Closed-loop flights, CPU, `zoh` | 50 flights | 3.6 s |
| Closed-loop flights, CPU, `continuous` | 100 flights | 102 s (4 network calls per step) |

**Full-size baseline run (same sandbox, 4 CPU cores, no GPU, 11 Dec 2026):**

| Step | Size | Time |
|---|---|---|
| Expert data, bundle δ = 1e-3 | 10k trajectories | 292 s |
| Expert data, bundle δ = 0.08 | 10k trajectories | 320 s |
| Eval set | 1k trajectories | 30 s |
| Training, CPU | 2M pairs, 60 epochs (not 500), ≈ 3 s/epoch | 185 s |
| Closed-loop flights, `zoh` | 500 flights | 2.1 s |
| Closed-loop flights, `continuous` | 100 flights | 4.8 s |

**First results (preliminary, 60 epochs only, 4-core sandbox):**
- Open-loop: best validation cosine loss 0.0085; held-out eval loss 7.4e-4.
- Closed-loop (`zoh`, 500 flights): final position error mean 37.2 million km, median 33.0 million km, p95 82.5 million km; velocity error mean 3.77 km/s; no divergence.
- Expert (exact optimal control, same 500 start states): 2.7 km and 5e-4 m/s, so the integrator is not the cause.
- So a tiny open-loop loss does not give a small closed-loop miss. Origer & Izzo report about 1.24 million km for a single behavioural-cloning flight before refinement, so a large miss is plausible, but 33 million km is much larger.

**Full 500-epoch baseline (12 Dec 2026, mema's laptop: RTX 4050, i5-13420H, Py3.13, torch 2.14.1+cu126):**
- Data: 20k train + 1k eval, 6 workers, 711 s (315 + 359 + 37 s).
- Training: requested 500 epochs, stopped at **416** when the plateau schedule pushed the LR below 1e-8; **572 s (~1.4 s/epoch)** on the GPU. Held-out **open-loop eval loss 4.29e-5** (was 7.4e-4 at 60 epochs). Best validation on the 80/20 train split (which mixes δ = 8%) was 9.15e-4.
- Closed-loop, 500 flights, dt = 0.01, no divergence:
  - `continuous`: median **2.197 million km** (mean 2.19M, p95 3.73M); velocity median 221 m/s.
  - `zoh` (control_dt = 0.05): median **3.576 million km** (mean 3.58M, p95 5.18M); velocity median 315 m/s.
  - Expert, same 500 starts, same RK4: 2.7 km / 5e-4 m/s, so the integrator is still not the cause.
- So 60 → 500 epochs cut the miss 33M → 3.6M km (`zoh`) and the open-loop loss 7.4e-4 → 4.3e-5: **most of the earlier gap was under-training.** The remaining ~2–4M km is a systematic accumulation error, well above the paper's pre-refinement 1.24M km (our transfer is also 5.39 yr, 17% longer than the paper's 4.62 yr, so there is more time for error to build).

**Diagnosis of the residual (`scripts/06_diagnose.py`, output in `runs/baseline/diagnostics/`):**
- **Closest approach** to the target, median over 500 flights: **535k km** (`continuous`) / **909k km** (`zoh`). No flight passes within 10⁴ km, so it approaches and then drifts away — an endgame/accumulation problem, not a gross divergence.
- **Does it leave the training bundle?** Nearest-neighbour distance from flown states to the training set, standardised: **1.62×** the expert states' distance (`continuous`), **2.24×** (`zoh`). The flown states drift out but stay fairly near the training data, so gross distribution shift is not the dominant cause (and `zoh` is measurably worse than `continuous`, as expected from the 2.9-day hold).
- **RQ1 core:** Spearman correlation between per-flight open-loop loss and closed-loop final error is **0.11** (`continuous`, p = 0.015) and **0.14** (`zoh`, p = 0.002). Open-loop loss barely predicts closed-loop error — early, single-configuration support for the RQ1 premise.
- Figures: `scatter_*.png` (open-loop vs closed-loop), `closest_approach_*.png`, `sample_trajectories_*.png`, `nn_distance_*.png`.

**Where this leaves M1:** the plain behavioural-cloning network does *not* yet "fly the transfer" to a tight tolerance. The paper reaches its headline numbers with a **second stage — fine-tuning through the flight dynamics on the final-state loss (Neural ODEs)**. That stage is now implemented in our pipeline (`closed_loop.fly_diff`, `gcnet/refine.py`, `scripts/05_refine.py`, `RefineConfig`), approved by mema on 11 Dec, and a GPU run on this 500-epoch network is in progress. The residual measured above is exactly what it targets (it optimises where the craft ends up, not per-step pointing). See `docs/review/2026-12-12-baseline-and-diagnosis.md` for the review write-up and figures.

**Nominal transfer time:** our solver gives 5.392 yr (7 of 64 multistarts converged, all to the same value), not the paper's 4.62 yr. **Checked 12 Dec 2026** (`docs/review/2026-12-12-nominal-tof-check.md`): constants, dynamics and start state match the paper (the start state also matches the Kepler elements in 2203.15490). A 200k-sample global search over final costates and a direct-method check find nothing shorter than 5.392 yr. 4.62 yr would need Γ ≈ 0.11 mm/s². We keep 5.392 yr; nothing in the data changes.


**Rough estimate for the i5-13420H + RTX 4050 laptop:**
- **Data:** about 5–10 minutes for 20k trajectories on 8 cores.
- **Training:** about 10–20 minutes on the GPU.
- **Flights:** well under a minute for 500 flights on the GPU.
