# Gap F: Locked-In Problem Statement (Simulation First)

**Status: LOCKED IN by mema on 11 Dec 2026.** Core = RQ1 + RQ2; RQ3 is the second experiment; RQ4 is a short section; radiation and hardware are future work.

*Compiled 11 Dec 2026. This builds on gap-F-aerospace.md. I opened every link below. Lines marked **my reasoning** are my own inference, not claims from any paper. *

---

## 1. The strongest point I found

When I read the PDFs of the two ESA/TU Delft papers, I found this:

- **Rudge et al. 2024/25** (https://arxiv.org/abs/2509.02369) evaluated the analog G&CNET **only open-loop**.
  - Their metric is 1 minus the cosine similarity between the network's thrust angles and the optimal angles on a validation set.
  - In the Discussion they say the noisy analog outputs **complicate numerically solving the spacecraft dynamics**, so they did not fly the spacecraft with the analog network in the loop.
  - The paper reports no final position or velocity errors.
- **Rudge et al. 2025** (https://arxiv.org/abs/2509.04506) also reports only average test-set loss. It reports no propagated trajectory. Its future work is energy estimation, on-chip training and hardware fabrication, not closed-loop evaluation.
- The **G&CNET papers themselves** judge a network by **closed-loop final-state error**, meaning where the spacecraft actually ends up (Origer & Izzo, https://arxiv.org/abs/2404.16908, and https://arxiv.org/abs/2405.18084).
  - Those papers use ideal floating-point networks.
  - Origer & Izzo's whole point is that small per-step imitation errors **add up over a flight**, which is why open-loop loss is a poor guide.

Put those three together:

> Nobody has flown a spacecraft guidance network in closed loop on a model of analog in-memory hardware, and nobody has done it for MTJs at all. The authors of the only analog G&CNET papers say the noise made closed-loop simulation difficult and left it out.

That is a **concrete, citable hole**. Filling it needs only Colab, and it uses both of your degrees.

---

## 2. Candidate problem statement

**Working title:**
*Closed-loop sensitivity of spacecraft guidance-and-control networks to MTJ crossbar non-idealities: low TMR, asymmetric stochastic writes and temperature.*

**One-sentence version:**
How low can an MTJ crossbar's TMR go, and how many write errors can it tolerate, before a spacecraft G&CNET running on it misses its landing or rendezvous target, and does open-loop imitation loss predict that failure point?

**Research questions:**

| # | Question | Gap it carries |
|---|---|---|
| RQ1 | **Does open-loop loss predict closed-loop failure?** For the same MTJ non-idealities, does the cosine-similarity loss Rudge used track the final position and velocity error, or does it miss failures that build up over a flight? | Core novelty (new) |
| RQ2 | **What is the minimum TMR and ADC resolution for a mission?** Map final-state error against TMR (about 50–200%) and ADC bits (4–9), and find the boundary where the spacecraft stays within tolerance. | Gap C |
| RQ3 | **Do asymmetric errors matter more than symmetric ones?** At equal total write-error rate, do MTJ-realistic asymmetric, log-normal write errors (Maps #4–5) degrade closed-loop control more than the symmetric stuck-at faults Rudge swept? Does noise-aware training on symmetric errors still protect against them? | Gaps B and E |
| RQ4 | **Is temperature a systematic error rather than random noise?** Weights programmed and calibrated at room temperature, then read at 125 °C (TMR about 100% → 70%, arXiv 2309.09797), shrink by a predictable factor. Does that bias hurt the landing task, where throttle magnitude matters, more than the transfer task, which only outputs a direction? | Gap C + aerospace range |

**My recommendation:** lock in **RQ1 + RQ2** as the paper's core. They're the cleanest and most novel. Make **RQ3** the second experiment, and keep **RQ4** as a short section or a follow-up. Radiation (sub-angle F3) becomes future work or a second paper.

---

## 3. Why this is the strongest of the four sub-angles

| Sub-angle (from gap-F-aerospace.md) | Novelty | Doable in simulation only? | Risk | Verdict |
|---|---|---|---|---|
| F1: MTJ-faithful G&CNET in software | High (no MTJ G&CNET exists) | Yes | Low | **Core, with closed loop added** |
| F2: Temperature as a TMR sweep | Medium-high | Yes | Low | **Folded in as RQ4** |
| F3: Radiation, cell vs periphery | High | Yes | **Medium-high**: no open-access MTJ periphery upset rates found yet, so you'd be guessing parameters | Future work or a second paper |
| F4: Physical hardware-in-the-loop tile | High | **No (needs funding)** | Medium | Phase 2, if funded |

**Closest existing work, and how this differs:**

| Paper | What it did | Why it isn't this |
|---|---|---|
| Rudge et al. 2509.02369, 2509.04506 | G&CNET on simulated PCM and RRAM | Open-loop only; no MTJ, no temperature |
| Origer & Izzo 2404.16908, 2405.18084 | G&CNETs judged by closed-loop final error | Ideal floating-point networks, no hardware model |
| Liu et al., IPNet (https://arxiv.org/abs/2512.15829) | MTJ stochastic neurons; steering-angle **regression** with a small hardware-in-the-loop test (49 neurons on 7 devices) | MTJ as a stochastic *neuron*, not crossbar weights; driving data, open-loop RMSE |
| Rodrigues et al. (https://arxiv.org/abs/2409.02528) | MTJ device computing tanh and its gradient | Classification only (Fashion-MNIST, CIFAR) |
| Louis et al. (https://arxiv.org/abs/2512.03966) | MTJ spiking neuron learns XOR in LTspice | Toy task |
| Chen, Liang et al., *Science Advances* (DOI 10.1126/sciadv.adu2663; news release: https://www.eurekalert.org/news-releases/1078389) | Memristor reservoir computer controls a rolling robot and a rotor arm **in closed loop** on real hardware | Shows analog closed-loop control is publishable. Not MTJ, not space, reservoir rather than crossbar MLP. *I read only the news release, not the paper.* |

**Caveat:** I can only search open-access sources. Run the search strings in Section 8 on IEEE Xplore and Scholar before you commit, to check that no paywalled paper already does this.

---

## 4. Simulation setup (a plan only; no code yet)

### 4.1 Benchmark tasks (published specs)

| Task | Network | Inputs → outputs | Metric | Source |
|---|---|---|---|---|
| Low-thrust transfer (asteroid belt → Earth rendezvous, time-optimal) | 3 × 128 softplus, **34,307 parameters** | 6 → 3 (thrust direction) | Final position and velocity error over 500 start states | 2404.16908, 2405.18084 |
| Mass-optimal landing on asteroid Psyche | 3 × 128 softplus, **34,564 parameters** | 7 → 4 (throttle + direction) | Final position and velocity error | same |
| *(Option)* SIREN version of the transfer | **8,963 parameters** with sine activations; matches a 1.48M-parameter softplus network on final error | 6 → 3 | same | 2405.18084 |

- **Practical tip (my reasoning):** start with the **transfer task**. Its output is a direction only, so it is simpler, and it's the one Rudge used, which makes direct comparison possible.
- **SIREN option:** a SIREN of about 9,000 parameters is the most *board-friendly* network for a later hardware phase.

### 4.2 Expert data

- I found **no public code or dataset release** in the G&CNET papers I read. You'll probably have to generate the optimal trajectories yourself.
- **ESA's open-source pykep** (https://esa.github.io/pykep/trajopt.html) offers low-thrust optimisers: Sims-Flanagan, zero-order-hold, and indirect (Pontryagin) methods that minimise mass or time. That's the natural tool. Check the installation page for Colab compatibility.
- **Fallback if this eats too much time:** a simpler 2-D lander with your own point-mass dynamics. Write to the ESA ACT authors and ask for their dataset. That's a normal request, and it also starts a useful contact.

### 4.3 MTJ crossbar model (parameters from Maps #1–7)

- **Cells:** binary (R_P or R_AP). Each weight is bit-sliced and stored on a differential pair or against a reference column.
  - **R_P:** about 5–10 kΩ (Map #6: R_P = 10 kΩ, arXiv 2309.09797).
  - **TMR sweep:** 50–200%. Commercial products need ≥ 150% (Map #6). Low-TMR designs fall below 100% (Maps #1–2).
- **Write errors (programming time, frozen per "chip"):**
  - Asymmetric: P→AP about 0.003, AP→P about 0.09 (Ray, arXiv 2604.22574, Map #4).
  - Log-normal spread across devices (Imamura, arXiv 2209.13828).
  - Compare against **symmetric** errors at the same average rate.
- **Read path:**
  - Column current goes to an ADC; sweep 4–9 bits (Rudge used 9).
  - Rows active per read: 8–128.
  - Read noise as a few percent (Rudge used about 1–2% for RRAM and PCM).
- **Temperature:**
  - Program and calibrate at 25 °C.
  - Run inference at TMR scaled to 70% of its room-temperature value at 125 °C (2309.09797), with R_P roughly constant (Wu 2001.05463, Map #6).
- **Tooling:**
  - IBM AIHWKit (Map #1) supports custom inference noise models; see the noise base class at https://aihwkit.readthedocs.io/en/stable/api/aihwkit.inference.noise.base.html. It is built around multi-level conductances, though.
  - **My reasoning:** a small custom PyTorch layer (binary cells, bit-slicing, ADC quantisation) may be simpler and easier to explain in a paper. AIHWKit then serves as a cross-check against Rudge's PCM and RRAM numbers.

### 4.4 Closed-loop evaluation (the new part)

- Propagate the spacecraft dynamics, calling the noisy MTJ network at every control step. Use the same 500 start states the G&CNET papers use.
- **Rudge's obstacle was noisy outputs making the integration hard. Two standard workarounds (my reasoning):**
  - **Zero-order hold:** hold each network output for a fixed control interval and integrate with a fixed-step solver.
  - Optionally add the **low-pass output filter that Rudge proposed as future work**. That is itself a small contribution.
- **Report both** open-loop loss and closed-loop final error for every configuration. RQ1 is the correlation, or lack of it, between the two.

### 4.5 Baselines

1. Floating-point network (ideal)
2. Digital 8-bit and 4-bit quantised network (no analog noise)
3. Rudge-style PCM and RRAM models in AIHWKit (re-creates their setup, now in closed loop)
4. MTJ model at commercial TMR (150%)
5. MTJ model at low TMR (≤ 100%), with symmetric errors and then asymmetric errors
6. #4 and #5 with noise-aware training (RandBET-style symmetric flips, Map #6) to test RQ3

### 4.6 Error model for RQ3 (shared with the gap E thread)

Use the spec in **Part E of docs/gap-E-asymmetric-errors.md**, so both studies use the same error model. The key points:

- **Apply errors to stored cell states, not to weights.** That way they work with the bit-sliced G&CNET weights.
- **The programming protocol decides which error directions are possible.** For example, reset-then-write only produces failed P→AP writes.
- **Match the actual average flip rate on the real weight map** when comparing symmetric and asymmetric errors.
- **Differential encoding may cancel the mean bias; a reference-column layout won't.** Treat the layout as an experimental factor.
- **G&CNETs have no BatchNorm.** The free fixes to test are re-fitting the biases, subtracting a per-column offset, and choosing which state stores a 1.
- **Sweep the ratio between the two error directions from 1/100 to 100**, because published devices disagree on which direction is worse.

---

## 5. Predictions to test (falsifiable; either answer is publishable)

| # | Prediction (my reasoning, not established) | If true | If false |
|---|---|---|---|
| P1 | Open-loop loss **underestimates** closed-loop degradation; some configurations with small loss still miss the target | Analog-IMC papers for control need closed-loop evaluation, a methodological point | Open-loop loss is a valid cheap proxy, which is a useful result for ESA's line of work |
| P2 | There's a sharp TMR × ADC-bits boundary, not a gradual decline | Gives a design rule: "a G&CNET needs at least X% TMR at Y bits" | A gradual trade-off curve, still a design chart |
| P3 | Asymmetric errors hurt more than symmetric errors at equal rate, because they bias weights in one direction and the bias adds up over a flight | Symmetric noise-aware training is not enough (gap E) | Symmetric models are adequate, which simplifies future work |
| P4 | The temperature-driven TMR drop hurts landing (throttle magnitude) more than transfer (direction only) | Task output design matters for thermal robustness | Both tasks are equally sensitive |

---

## 6. What hardware adds later (if funded)

- **One validation point, not a full chip.** Build a single-column switched-resistor tile (gap A; Part F of gap-F-aerospace.md). Measure its actual error at 2–3 TMR settings and plug those measured statistics into the closed-loop simulation (gap D's method).
- **Cost:** low. The simulation paper stands on its own. The board turns it into a "simulation + hardware-calibrated" journal extension.
- **The SIREN network** (about 9,000 parameters) is the best candidate if you ever want the *whole* network on a board.

---

## 7. Risks and how to handle them

| Risk | Mitigation |
|---|---|
| Generating optimal trajectories takes longer than expected | Start with pykep's ready-made problems; fall back to a 2-D lander; ask the ESA ACT authors for data |
| A paywalled paper already did closed-loop analog G&CNET | Run the Section 8 searches first; if one exists, pivot to RQ3/RQ4 (MTJ-specific), which stay new |
| Closed-loop integration blows up with noisy outputs | That's a finding in itself (it's why Rudge stopped). Use fixed-step integration with zero-order hold, and report the divergence rate as a metric |
| Reviewers ask "why MTJ rather than RRAM?" | Radiation hardness of the MTJ cell (Montoya 2020, gap-F-aerospace.md), no drift, and endurance. Say plainly that low TMR is the price |
| Scope creep (radiation, hardware, RL) | Lock RQ1 + RQ2; everything else goes in the future-work paragraph |

**Rough size (my reasoning):** RQ1 + RQ2 on the transfer task alone is about the size of a 4-page IEEE conference or workshop paper. Adding RQ3, RQ4 and the landing task makes it a letter or journal-length study.

---

## 8. Search strings to run before locking in (check paywalled venues)

- IEEE Xplore: `("guidance and control" OR "G&CNET" OR spacecraft) AND ("in-memory computing" OR memristor OR MRAM OR crossbar)`
- Scholar: `"closed-loop" "analog in-memory" neural network controller noise trajectory`
- Scholar: `MRAM OR "magnetic tunnel junction" "neural network controller" OR "control policy" crossbar`
- Scholar: `"Rudge" "Izzo" memristor guidance control 2025 2026` (to catch any follow-up that added closed loop)
- arXiv: `all:"guidance and control networks" AND all:(hardware OR analog OR quantization)`

---

## New links verified this round

| Paper | Link | Used for |
|---|---|---|
| Origer & Izzo, G&CNETs with Periodic Activation Functions | https://arxiv.org/abs/2405.18084 | Exact parameter counts; the 8,963-parameter SIREN |
| Liu et al., Human-like Working Memory from Artificial Intrinsic Plasticity Neurons (IPNet) | https://arxiv.org/abs/2512.15829 | Closest MTJ regression with hardware in the loop |
| Rodrigues et al., MTJ Design for Neuromorphic Edge Computing | https://arxiv.org/abs/2409.02528 | MTJ-in-NN, classification only |
| Louis et al., A CMOS+X Spiking Neuron with On-Chip ML | https://arxiv.org/abs/2512.03966 | MTJ neuron, XOR only |
| Chen, Liang et al., *Science Advances* (reservoir robot control) | DOI 10.1126/sciadv.adu2663 (read via news release only) | Analog closed-loop control precedent |
| pykep trajectory optimisation (ESA) | https://esa.github.io/pykep/trajopt.html | Expert-trajectory generation |
| AIHWKit noise base class | https://aihwkit.readthedocs.io/en/stable/api/aihwkit.inference.noise.base.html | Custom device modelling |
