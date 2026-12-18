# Gap F Study Plan: Closed-Loop Spacecraft G&CNET on a Simulated MTJ Crossbar

*Written 11 Dec 2026 for the locked-in problem in gap-F-lock-in.md. It assumes free Google Colab only, with no hardware. Facts taken from papers are cited. Everything marked **(my choice)** is a design decision you can change.*

**Before Week 1:** your novelty check, the Section 8 searches in gap-F-lock-in.md. If a matching paper turns up, stop and re-plan.

---

## 1. Task choice: the transfer first, the landing as a stretch goal

| | Low-thrust transfer (**pick this**) | Psyche landing (stretch) |
|---|---|---|
| Source | Origer & Izzo, https://arxiv.org/abs/2404.16908 | same |
| Objective | Time-optimal | Mass-optimal, free final time |
| Network | 3 × 128 softplus, linear output, 34,307 params (https://arxiv.org/abs/2405.18084) | 3 × 128 softplus, sigmoid on throttle, 34,564 params |
| Output | Thrust **direction** only | Throttle **and** direction |
| Training loss in the paper | Cosine similarity | MSE-type |
| Matches Rudge's analog study? | **Yes**: Rudge used 1 − cosine similarity on a low-thrust transfer (2509.02369) | No |
| Needed for | RQ1, RQ2, RQ3, RQ4 (transfer half) | RQ4 prediction P4 only |

**Why the transfer:**

- **Rudge used it.** The open-loop half of RQ1 then uses exactly Rudge's metric, which makes the comparison clean.
- **It has one control output.** The network outputs a direction only, so there's no throttle to complicate the analysis.
- **The physics is simple.** The paper uses a rotating frame with constant thrust acceleration and Sun-only gravity (2404.16908).

Add the landing task only if Weeks 1–8 run on time.

---

## 2. Expert data: how to generate the optimal transfers

### 2.1 What ESA did (from the papers)

- **Method: "Backward Generation of Optimal Examples" (BGOE).** Introduced by Izzo & Öztürk, https://arxiv.org/abs/2002.09063, and reused by Origer & Izzo 2404.16908.
  - **Step 1, solve one nominal trajectory.** It's an optimal-control problem solved with Pontryagin's principle by shooting. They used the SNOPT solver; Izzo & Öztürk used an ε-continuation from 0.1 down to 10⁻⁶.
  - **Step 2, perturb the end.** Change the *final* costates by a small random amount δ, then fix one costate so the free-final-time condition still holds.
  - **Step 3, integrate backwards in time.** Every backward run is itself an optimal trajectory, so you never need a new optimisation per sample.
- **Origer & Izzo's transfer set:**
  - 400,000 trajectories × 100 samples each, so 40M state–action pairs.
  - Perturbation bundles of δ = 1‰ and 8%.
  - Backward time from 1 to 1.07 × the nominal time of flight.
  - Evaluation uses a separate set of 1,000 trajectories at δ = 1‰.
- **Their integrator:** heyoka (Taylor method, tolerance 10⁻¹⁶).
- **Their training:** 80/20 train/validation split, Adam, learning rate 5 × 10⁻⁵, 500 epochs, learning rate cut by 90% on a 10-epoch plateau.
- **Not visible in the HTML I read:** the appendix constants (thrust acceleration Γ, orbit radius R, initial conditions). **Get them from the PDF:** https://arxiv.org/pdf/2404.16908

### 2.2 What you do on free Colab (my choice)

- **Start small:** 10,000–20,000 trajectories × 100 samples, giving 1–2M pairs. That's enough for a 34k-parameter MLP and fits Colab RAM and your Drive quota. Scale up only if accuracy is clearly limited by data.
- **Nominal solve, two routes:**
  - **(a) Your own shooting solver** using scipy's root finder on the state + costate equations. It's a small problem, and it teaches you the method.
  - **(b) ESA's pykep.** It has indirect (Pontryagin) single-shooting problems that minimise time or mass (https://esa.github.io/pykep/trajopt.html).
    - Install with `pip install pykep`. Wheels exist for Linux, which is what Colab runs. It needs **Python ≥ 3.11**. Check Colab's Python version first.
    - pykep's built-in problems use heliocentric two-body dynamics, *not* Origer's rotating-frame constant-acceleration model. So you'd either adapt it or use route (a). **I recommend (a) for the transfer**, with pykep as a cross-check on the nominal solution.
- **Backward propagation:** scipy's adaptive integrator with tight tolerances (around 10⁻¹⁰) in place of heyoka. That's fine for data generation.
- **Sanity check:** your nominal solution should have a time of flight close to **4.62 years** (2404.16908). If it doesn't, stop and debug before generating data.
- **Fallback if BGOE stalls past Week 3:**
  - Email the ESA ACT authors and ask for their dataset.
  - Or switch to a 2-D planar version of the same transfer, which is a quicker build. Note the change in the paper.

---

## 3. The simulated MTJ crossbar (parameter ranges)

### 3.1 How a layer is mapped (my choice, with the standard options)

- **Weights:** quantised to **8-bit signed**, then **bit-sliced** onto binary MTJ cells, one cell per bit. Rudge used 8 bit-slices per weight (2509.02369).
- **Encoding, a variable you test:**
  - **Differential pair:** a positive column and a negative column, subtracted.
  - **Reference column:** a single column, with a fixed reference column subtracted.
  - Gap E Part E-2 explains why this choice decides whether asymmetric errors become a bias.
- **Where the subtraction happens, also a variable:**
  - **Analog, before the ADC:** the large shared current cancels, but noise doesn't.
  - **Digital, after the ADC:** the large shared current from all the AP cells uses up ADC range.

  **My reasoning:** this second choice is the mechanism linking TMR and ADC bits. At low TMR, the useful signal per cell is only R_P × TMR / (1 + TMR) worth of difference, sitting on top of a large shared current.
- **Inputs:** the 128 hidden activations are applied through **7-bit DACs**, as in Rudge.
- **The ADC reads one group of rows at a time,** and the partial sums are added digitally.

### 3.2 Parameter table

| Parameter | Baseline value | Sweep range | Source |
|---|---|---|---|
| R_P | 6 kΩ (normalised in the simulation) | fixed | Maps #1, #6 (R_P 5–10 kΩ; 10 kΩ in 2309.09797) |
| TMR | 150% (commercial floor) | **50, 70, 100, 150, 200%** | ≥ 150% needed commercially (Wu 2001.05463); low-TMR designs < 100% (Maps #1–2) |
| Device spread (R_P, R_AP) | log-normal, σ/μ = 5% | 0–10% | process variation σ/μ 5% (2309.09797) |
| Read noise per read | Gaussian, 1% of cell current | 0.5–3% | **Stand-in**: Rudge's RRAM (~1%) and PCM (~2%) values; I haven't found an MTJ-specific number |
| ADC resolution | 9 bits (Rudge) | **4, 5, 6, 7, 8, 9** | 2509.02369 |
| ADC range | calibrated once at 25 °C to the 99.9th-percentile column current | fixed | my choice |
| Rows active per ADC read | 32 | **16, 32, 64, 128** | Map #5 (ESP32-S3 handles ~8–16; chips go higher) |
| DAC resolution | 7 bits | fixed | 2509.02369 |
| Write errors (RQ3) | off for RQ1/RQ2 | see 3.3 | gap E Part E-4 |
| Temperature (RQ4) | 25 °C | **25, 50, 75, 100, 125 °C** | TMR 100% → 70% at 125 °C, R_P ~constant (2309.09797; Wu 2001.05463) |

**Temperature model (my choice):**

- Scale TMR linearly from its room-temperature value down to 0.7× at 125 °C. Keep R_P fixed.
- Keep the ADC calibration from 25 °C. That's the realistic "calibrated on the ground, flying hot" case.
- **Optional second arm:** recalibrate at each temperature. That tests a cheap fix.

### 3.3 Write-error model for RQ3 (from gap E, docs/gap-E-asymmetric-errors.md Part E)

- **Apply errors to stored cell states, not to weights.** Corrupt the P/AP state array, then decode it back to weights.
- **Two programming protocols:**
  - **Reset-then-write.** Only failed P→AP writes can occur.
  - **Direct overwrite of random previous contents.** Both directions can occur.
- **Direction ratio r = p(AP→P) / p(P→AP): sweep 1/100 … 100**, both ways.
  - Ray 2604.22574 reports about 30×, with AP→P worse.
  - Le 2025 reports about 100×, with P→AP worse.
- **Per-cell spread:** log-normal around each direction's mean (Imamura 2209.13828).
- **Average error rate:** 10⁻⁷, 10⁻⁶, 10⁻⁵, 10⁻⁴ (realised, after write-verify). *Changed 12 Dec 2026 with mema's OK from 10⁻⁴–5 × 10⁻², because 10⁻³ already wrecks every flight; sources in `docs/gap-E-error-model.md`.* Always match the **realised** average flip rate on the real weight map when you compare against symmetric errors.
- **Optional extras:**
  - Back-hopping cells: 0.1–5% of cells, with an error floor of about 1.5% (Devolder 2006.05108).
  - Read disturb: one-way, 10⁻⁶–10⁻³ per read (Cho & Gupta 2306.05219).
- **Cheap fixes to test (no BatchNorm in a G&CNET):**
  - Re-fit only the biases on a small calibration set.
  - Subtract each column's offset.
  - Choose which state stores a 1.
  - The output low-pass filter that Rudge proposed.
- **Robust-training baseline:** RandBET-style symmetric bit-flip injection during training (Stutz 2006.13977). Code: https://github.com/davidstutz/random-bit-error-robustness

### 3.4 "Chips" and seeds

- **Every random draw (spread, write errors) defines one "chip".** Run **20 chips per configuration** and report the mean and the worst 5%. Fix the random seeds and log them.
- **Unit test before any sweep:** with TMR = 10⁶%, a 16-bit ADC, zero noise and zero errors, the MTJ layer must reproduce the 8-bit digital network exactly.

### 3.5 RQ5: evolutionary fine-tuning on a flawed chip (mitigation, added 11 Dec 2026)

**The question:** once a low-TMR or error-hit chip is programmed and fails closed loop, can a gradient-free evolutionary search recover the success rate? It would tune only the few parameters that stay in digital registers, judged directly by **closed-loop flights**.

- **Why evolution here (my reasoning):**
  - The fitness we care about (did the spacecraft arrive?) isn't differentiable through ADC quantisation and per-chip random errors.
  - The MTJ weights themselves are fixed once programmed.
  - ESA's own group uses evolutionary optimisation routinely through pygmo/pagmo (https://esa.github.io/pygmo2/). That's a natural fit for this audience.
- **What evolves:**
  - The 387 biases (digital).
  - Optionally a per-column gain/offset trim (2 × 3 × 128 numbers).
  - Optionally the 387-parameter output layer, if kept digital.
  - Never the 33,920 MTJ weights.
- **Method:** CMA-ES via the `cma` Python package, with population 32, about 200 generations, and initial step 0.02. pygmo's SADE / xNES serve as a cross-check.
- **Fitness:** success rate on 64 training start states (not the 500 evaluation ones), with mean final error as a tie-breaker. Each fitness call is one batched GPU flight.
- **Baselines to beat:**
  - The no-retraining fixes from RQ3: bias re-fit with gradient descent on open-loop loss, column offset subtraction, and output low-pass filter.
  - Rudge's re-training after degradation (2509.02369).
- **Metrics:**
  - Closed-loop success rate before and after evolution, on the held-out 500 flights, per chip.
  - How many fitness flights it costs.
  - Whether one evolved trim transfers to other chips or temperatures.
- **Risk:** cost. 200 generations × 32 candidates × 64 flights is about 410k flights per chip. That's feasible batched on the RTX 4050 (minutes to an hour per chip), but run it only on the 3–5 worst chips from RQ2/RQ3.

---

## 4. Metrics for each research question

### 4.1 Shared closed-loop evaluation

- **Start states:** 500 per configuration, from the held-out δ = 1‰ bundle. That matches the "batch of 500" in 2404.16908.
- **Flying the spacecraft:**
  - Fixed-step RK4, all 500 flights batched in PyTorch.
  - The network is called every control step, and its output is **held constant** between calls.
  - Pick a control interval in Week 4 so the ideal network matches its open-loop accuracy. Keep it fixed afterwards.
  - This is the workaround for the difficulty Rudge reported in integrating noisy outputs (2509.02369).
- **Per-flight outputs:**
  - Final position error and final velocity error, relative to the target.
  - Time to target, or extra time against the optimum.
  - Divergence flag: the integration blew up or the error exceeded 10× the target radius (my threshold).
- **Success:**
  - Final error must be within a tolerance **fixed in Week 4, before any MTJ sweep**. Suggested: 2× the ideal network's 95th-percentile final error.
  - Write the tolerance down before you see MTJ results. That stops you choosing a threshold that flatters the results.
  - Izzo & Öztürk used a similar success-rate criterion (2002.09063: success if their equinoctial distance < 0.01).

### 4.2 Metrics per research question

| RQ | Main metric | Supporting metrics | Main figure |
|---|---|---|---|
| **RQ1:** open-loop vs closed-loop | **Spearman rank correlation** between open-loop loss (1 − cosine similarity, Rudge's metric) and closed-loop final error, across all configurations | **"False-safe" rate:** share of configurations whose open-loop loss is within Rudge's reported range but which fail closed loop | Scatter plot of open-loop loss against closed-loop final error, coloured by TMR |
| **RQ2:** minimum TMR and ADC | **Success-rate heatmap**, TMR × ADC bits, one heatmap per rows-active setting | Minimum TMR reaching ≥ 95% success at each ADC width, with a 95% confidence interval over the 20 chips | Heatmap plus a "boundary" line |
| **RQ3:** asymmetric vs symmetric errors | **Difference in success rate** between asymmetric and symmetric errors at equal realised average flip rate | Effect of the direction ratio; differential against reference encoding; each fix; RandBET-trained vs normal | Success rate against average flip rate, one line per ratio |
| **RQ5:** evolutionary fine-tuning | **Closed-loop success rate before vs after evolution**, per flawed chip | Fitness flights used; transfer of an evolved trim to other chips and temperatures; comparison with RQ3's cheap fixes | Before/after bars per chip, plus a learning curve |
| **RQ4:** temperature | **Success rate against temperature** (25–125 °C), with 25 °C calibration | With recalibration; transfer vs landing (if the landing task is done) | Two lines (fixed vs recalibrated) per task |

**Baselines in every figure:**

1. The floating-point network.
2. Digital 8-bit and 4-bit networks.
3. *(Optional, if it installs cleanly)* AIHWKit PCM and RRAM inference models re-creating Rudge's setup in closed loop (https://aihwkit.readthedocs.io/en/stable/api/aihwkit.inference.noise.base.html).

---

## 5. Compute budget on free Colab (my estimates)

- **Training:** a 34k-parameter MLP on 1–2M pairs trains in minutes to tens of minutes per run, even on CPU. A T4 GPU helps but isn't essential.
- **Closed-loop flights:** batched in PyTorch, 500 flights × a few thousand control steps run in seconds to minutes per configuration.
- **RQ2 sweep size:** 5 TMR × 6 ADC × 4 rows-active settings × 20 chips gives **2,400 configurations**.
  - **First pass:** run it at rows-active = 32 only, which is 600 configurations.
  - Expect several Colab sessions. Write results to Google Drive after every configuration, so a disconnect loses nothing.
- **Logging:** one CSV row per configuration and chip, listing all parameters, the seed, the open-loop loss and the closed-loop metrics. The figures are all made from that CSV.

---

## 6. Week-by-week schedule (about 8–10 hours a week)

| Week | Work | Deliverable or check |
|---|---|---|
| 0 | **You:** novelty searches (gap-F-lock-in.md, Section 8) | Go or re-plan |
| 1 | Read 2404.16908 (PDF appendix) and 2002.09063 closely. Write down every constant. Set up Colab, a Drive folder and a CSV logging template | A one-page "problem constants" note |
| 2 | Code the transfer dynamics and the state + costate equations. Solve the nominal trajectory (route a); cross-check with pykep if practical | **Nominal time of flight ≈ 4.62 years** |
| 3 | BGOE generator: perturb final costates, integrate backwards. 10–20k trajectories × 100 samples, saved to Drive | Dataset, plus plots of a few trajectories |
| 4 | Train the ideal 3 × 128 softplus network. Measure open-loop loss. Build the batched closed-loop simulator. **Fix the control interval and the success tolerance** | **Milestone M1:** ideal network flies the transfer; reference numbers frozen |
| 5 | Digital 8-bit and 4-bit baselines, open and closed loop. *(Optional)* AIHWKit PCM/RRAM baseline | Baseline table |
| 6 | Build the MTJ crossbar layer: binary cells, bit-slicing, both encodings, DAC/ADC, read noise, spread. Run the unit test from 3.4 | Unit tests pass |
| 7 | RQ1 + RQ2 sweep at rows-active = 32, then the other rows-active settings if time allows | Full CSV |
| 8 | Analyse RQ1 and RQ2, make the figures, draft the results section. **Go/no-go check:** is there a clear finding? | **Milestone M2:** core-paper figures |
| 9 | RQ3: build the gap E error model, symmetric vs asymmetric at matched rate, sweep the direction ratio | RQ3 figure |
| 10 | RQ3: cheap fixes plus RandBET-style training | RQ3 fixes table |
| 10–11 | **RQ5:** CMA-ES fine-tuning on the 3–5 worst chips from RQ2/RQ3 (GPU-batched flights) | RQ5 figure |
| 11 | RQ4: temperature sweep on the transfer (with and without recalibration). Landing task only if ahead of schedule | RQ4 figure |
| 12 | Write a 4-page IEEE-format draft (core = RQ1 + RQ2; RQ3/RQ4 as space allows) | **Milestone M3:** full draft |
| 13–14 | Buffer: fix whatever slipped, ask someone to review the draft, pick a venue | Submission-ready draft |

**Decision points:**

- **End of Week 3:** if BGOE isn't working, take the fallback from Section 2.2.
- **End of Week 8:** if the RQ1 and RQ2 results are clear, they alone are enough for a workshop or conference paper. RQ3 and RQ4 then extend it toward a letter or journal version.

---

## 7. What's deliberately out of scope

- Radiation effects, sub-angle F3. That's future work or a second paper.
- Any physical board, sub-angle F4. Phase 2, if funded.
- Reinforcement-learning-trained policies (Holt 2507.19535). Mention them as future work.
- Training on the hardware model, beyond the RandBET-style baseline.

---

## 8. Sources used in this plan (all opened)

- Origer & Izzo, Neural ODEs for G&CNETs: https://arxiv.org/abs/2404.16908
- Origer & Izzo, G&CNETs with periodic activations: https://arxiv.org/abs/2405.18084
- Izzo & Öztürk, BGOE for interplanetary transfers: https://arxiv.org/abs/2002.09063
- Rudge et al., memristor G&CNET (open-loop only): https://arxiv.org/abs/2509.02369
- Rudge et al., temporal averaging: https://arxiv.org/abs/2509.04506
- Chen et al., MRAM read margin vs temperature: https://arxiv.org/abs/2309.09797
- Wu et al., STT-MRAM test survey: https://arxiv.org/abs/2001.05463
- Stutz et al., RandBET: https://arxiv.org/abs/2006.13977 and its code https://github.com/davidstutz/random-bit-error-robustness
- pykep trajectory optimisation: https://esa.github.io/pykep/trajopt.html and installation: https://esa.github.io/pykep/installation.html
- AIHWKit noise models: https://aihwkit.readthedocs.io/en/stable/api/aihwkit.inference.noise.base.html
- Write-error parameters: gap E document, Part E-4 (Ray 2604.22574, Imamura 2209.13828, Devolder 2006.05108, Cho & Gupta 2306.05219)
