# Gap E Deep Dive: Asymmetric (Biased) MTJ Errors versus Robust Training

*Compiled 11 Dec 2026, round 1 of the ongoing gap E thread. Every link below was opened. Numbers come from the papers' text as read on the web, so check them against the PDF before you cite them. Gap letters A–F refer to Maps #1–#7. General batches continue in the lit-map files and radiation lives in gap-F-aerospace.md, so neither is repeated here.*

---

## 0. Where gap E stood before this round (recap)

Gap E asks: **robust-training methods for bit errors assume symmetric or zero-mean errors, but real MTJ errors are lopsided. Do those methods still work under an MTJ-realistic error model?**

| Evidence | Source (map) | What it says |
|---|---|---|
| ~30× directional write asymmetry | Ray et al., arXiv 2604.22574 (Map #4) | WER 0.003 (P→AP) vs 0.09 (AP→P), 10 ns STT pulse |
| Per-cell WER spread is log-normal | Imamura et al., arXiv 2209.13828 (Map #4) | One global BER is unrealistic |
| Back-hopping in one direction only | Devolder et al., arXiv 2006.05108 (Map #5) | WER can **rise** with write voltage; WER ~1.5% floor |
| Back-hopping as a test defect | Yuan et al., DATE 2023 (Map #7) | Operation- and direction-dependent faults |
| Graded pinholes | Wu et al., TETC 2019 (Map #7) | R_P and TMR fall together |
| Five methods assume symmetric errors | Feng 2508.11940, Stutz 2006.13977 (RandBET), CRAFT 2302.03862, NFT 2305.14561, MCEL 2603.05048 (Maps #2, #6, #7) | Uniform flips, zero-mean noise or SA0/SA1 lumped together |

This round set out to find (1) anyone who already did this, (2) more device evidence for **which** direction fails and why, and (3) cheap fixes that might absorb the bias.

**Headline:** Gap E survives, but it must be stated more narrowly than before. Two findings change the story:

1. **Asymmetric *stuck-at* faults are already studied for RRAM** (SA0:SA1 = 9:1 in FARe, below). Gap E is therefore not "nobody models asymmetry". It is "nobody models MTJ-style **transient, per-write, direction-dependent, per-cell-varying** errors and benchmarks robust training under them".
2. **Stutz et al. already tested RandBET on one real SRAM chip biased toward 0→1 flips, and it generalized "surprisingly well".** This is the strongest counter-evidence. The MTJ case differs (about 30× to 100× asymmetry, log-normal spread, back-hopping), but a reviewer will cite this, so the experiment has to push the asymmetry far past what that chip showed.

---

## Part A: Counter-evidence and closest prior work (read these first)

### A1. Random and Adversarial Bit Error Robustness: Energy-Efficient and Secure DNN Accelerators (2021/2022)

- **Authors:** D. Stutz, N. Chandramoorthy, M. Hein, B. Schiele
- **Link:** https://arxiv.org/abs/2104.08323 (journal extension of the MLSys'21 RandBET paper, arXiv 2006.13977; the arXiv page lists no venue)
- **Code:** https://github.com/davidstutz/random-bit-error-robustness and https://github.com/davidstutz/mlsys2021-bit-error-robustness
- **What they solved:**
  - Extends RandBET (random bit error training) with adversarial bit errors.
  - **Tests generalization to two profiled SRAM chips.** Chip 2 has errors "strongly aligned along columns and biased towards 0-to-1 flips". RandBET still "generalizes surprisingly well".
  - Training on a fixed profiled error pattern (PATTBET) does **not** generalize to random patterns (error rises from 7.4% to 61.6% at p = 2.5%).
- **What they ignored or simplified:**
  - The main model still assumes "bit flips to 1 and 0 are equally likely".
  - The bias of the profiled chip is not quantified as a ratio on the page I read, and it is SRAM (voltage-scaling errors), not MTJ.
  - Weights are mapped linearly to memory with no placement of vulnerable bits.
- **Authors' own limitations and future work (clues):**
  - Refining to asymmetric flips needs chip characterization and risks "overfitting to few specific memories/chips".
  - Robustness of inputs and activations "remains difficult".
- **Parameters:** 8-bit and 4-bit (2-, 3-bit in supplement); BER 0.001% to 2.5%; profiled chip BER 0.14–1.08% (chip 2) and 0.86–2.75% (chip 1); CIFAR-10 (SimpleNet ~5.5M weights), CIFAR-100 (WRN), TinyImageNet (ResNet-18), MNIST.
- **Why it matters to you:** This is the result gap E must explain or beat. Likely reasons it might not carry over to MTJs: (a) the MTJ asymmetry is larger (30–100×), (b) in a **binary** MTJ weight one flip is a full sign change, not one bit of eight, and (c) MTJ errors vary per cell and per write. Treat "does RandBET still generalize at 30× and 100× asymmetry, with log-normal cells?" as the sharp version of gap E.

### A2. FARe: Fault-Aware GNN Training on ReRAM-based PIM Accelerators (2024)

- **Authors:** P. Dhingra, C. Ogbogu, B. K. Joardar, J. R. Doppa, A. Kalyanaraman, P. P. Pande
- **Link:** https://arxiv.org/abs/2401.10522 (no venue on the page)
- **What they solved:**
  - Fault-aware training and mapping for graph neural networks on ReRAM.
  - **Uses an asymmetric stuck-at model, SA0:SA1 = 9:1** (following prior work), and also tests 1:1.
  - Finds SA1 faults hurt more (they cause "weight explosion" near the MSB) and exploits this with weight clipping and SA1-aware mapping.
- **What they ignored or simplified:**
  - Stuck-at faults are permanent and uniform within a crossbar; no transient write errors.
  - Fault density capped at 5%; simulation only (NeuroSim + PyTorch).
- **Authors' own limitations and future work:** Edge-scale graphs only; post-deployment faults are a worst-case assumption. No explicit future-work section.
- **Parameters:** Fault density 1–5%; GCN, GAT, GraphSAGE on PPI, Reddit, Ogbl, Amazon2M (and DDI); <1% loss at 9:1 up to 5% density; ~1% timing overhead.
- **Why it matters to you:** Shows that **asymmetric fault-aware training already exists for RRAM stuck-at faults**. Your related-work section must cite this kind of paper and say what is different for MTJs: transient (per-write) errors, per-cell log-normal rates, back-hopping, and binary storage.

### A3. Drop-Connect as a Fault-Tolerance Approach for RRAM-based DNN Accelerators (2024)

- **Authors:** M. Xiang, X. Xie, P. Savarese, X. Yuan, M. Maire, Y. Li (U. Chicago, TTIC)
- **Link:** https://arxiv.org/abs/2404.15498 (no venue on the page)
- **What they solved:** Drop-connect training tolerates SA1 faults (weights read as 0). Less than 2% loss for VGG and MobileNetV2 at 10% SA1.
- **What they ignored or simplified:** Models only SA1 (citing SA1 as 9.04% of RRAM faults), so it is one-directional by construction. In-house simulator, 100 random crossbars, no hardware.
- **Authors' own limitations and future work:** Works poorly on 1×1 convolutions; widening the network costs energy; higher fault rates need "other machine learning and system techniques".
- **Parameters:** ResNet-20, MobileNetV2, VGG-13 on CIFAR-10; SA1 rates 10–30%.
- **Why it matters to you:** A one-direction fault model is a natural extreme point for your asymmetry sweep (ratio → ∞). Drop-connect is also a cheap extra baseline.

### A4. On the Asymmetry of Stuck-at Fault Sensitivity in Memristive Neural Architectures (2024)

- **Authors:** M. N. Mondal, A. B. Chowdhury, S. Prajapati, S. Sur-Kolay, B. B. Bhattacharya
- **Venue:** IEEE ITC India 2024. DOI: https://doi.org/10.1109/ITCIndia62949.2024.10652097
- **Open access:** Not found. Record page: https://digitalcommons.isical.ac.in/conf-articles/884 (no PDF there). Scholar: `"On the Asymmetry of Stuck-at Fault Sensitivity in Memristive Neural Architectures"`
- **What they solved (abstract only):** SA0 and SA1 faults degrade memristive-crossbar NN accuracy very unequally, contradicting a common assumption.
- **What I could not check:** Parameters, networks and limitations. Read the PDF through your institute library before citing.
- **Why it matters to you:** An Indian test-conference paper making the "asymmetry matters" argument for RRAM. Good related work, and ITC India could be a venue for you.

---

## Part B: Device evidence on direction and mechanism

### B1. Joint Optimization of Codeword Bit Distribution and Detection Threshold for Asymmetric STT-MRAM Channel (2026)

- **Authors:** T. A. Nguyen, J. Lee (Soongsil University)
- **Venue:** *Sensors* 26(5):1442, Feb 2026, open access. https://doi.org/10.3390/s26051442
- **What they solved:**
  - A three-stage **asymmetric STT-MRAM channel model**: a binary asymmetric channel for write errors, a **Z-channel for read disturb** (one direction only) and a Gaussian mixture for sensing (R0 ~ N(μ0, σ0²), R1 ~ N(μ1, σ1²)).
  - Co-optimizes the fraction of 0s in codewords and the read threshold.
- **What they ignored or simplified:** Storage coding only, no neural networks. Re-tuning for temperature or aging is offline. The binomial approximation assumes i.i.d. inputs.
- **Authors' own limitations:** Sensitivity to model mismatch (only partly visible on the page).
- **Parameters:** 0 = P (low R), 1 = AP. **They state P→AP (0→1) fails much more often than AP→P**, because P→AP has lower STT efficiency and needs more current. Numeric P1, P0 were not in the text I could read.
- **Why it matters to you:** (1) A ready-made, citable error-model structure you can borrow: asymmetric write + one-way read disturb + Gaussian sensing. (2) **It says the opposite direction to Ray et al.** (Map #4: AP→P worse). So the dominant direction depends on the device and how it is written. Your experiment should sweep the ratio both ways, not assume one.

### B2. Improving MRAM Performance with Sparse Modulation and Hamming Error Correction (2025)

- **Authors:** N. Le, T. A. Nguyen, J.-H. Lee, J. Lee (Soongsil University)
- **Venue:** *Sensors* 25(13):4050, 2025, open access. https://doi.org/10.3390/s25134050 (PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC12251944/)
- **What they solved:** Sparse (few-1s) coding plus a sliding-window dynamic read threshold, so fewer bits sit in the error-prone direction.
- **What they ignored or simplified:** Simulation only (540 M bits); single-error correction; no NN.
- **Authors' own limitations and future work:** Slightly worse than the 56/63 code at σ0/μ0 = 16%; future work is applying it to other emerging memories.
- **Parameters:** P→AP write error ~2×10⁻⁴; effective crossovers **p1 = 1.02×10⁻⁴ vs p0 = 10⁻⁶ (about 100× asymmetry)**; resistance spread σ0/μ0 = 5–16%.
- **Why it matters to you:** A second number for the asymmetry ratio (about 100×, in the opposite direction from Ray's 30×). "**Store fewer bits in the error-prone state**" is the storage community's fix. Its NN equivalent (choose which MTJ state means +1, per layer) is a free baseline you must include.

### B3. XNOR-VSH: Valley-Spin Hall Effect-based Synaptic Crossbar for BNNs (2022 or later)

- **Authors:** K. Cho, S. K. Gupta (Purdue)
- **Link:** https://arxiv.org/abs/2306.05219 (year and venue not on the page)
- **What they solved:** A compact XNOR bit-cell; compared against STT and SOT XNOR arrays.
- **Key clue for gap E:** **Read disturb is one-way and depends on the device type.** XNOR-STT can only be disturbed AP→P, XNOR-SOT only P→AP, and the VSH cell both ways.
- **What they ignored:** No write error rate analysis; HSPICE only; endurance not assessed.
- **Authors' own future work:** Endurance-aware benchmarking against other memories.
- **Parameters:** 64×64 array, 8 rows active; V_READ 0.1 V (STT), 0.2 V (SOT), 0.4 V (VSH); TMR ~500%; Δ ~50 kT; read disturb margin 91.5% (VSH) vs 88.1% (STT) / 80.5% (SOT).
- **Why it matters to you:** Read disturb adds a **second, separate one-way error** on every inference read, and its direction can be opposite to the write asymmetry. The error model should include it as its own term (the Z-channel in B1).

### B4. Offset Fields in Perpendicularly Magnetized Tunnel Junctions (2019)

- **Authors:** T. Devolder, R. Carpenter, S. Rao, W. Kim, S. Couet, J. Swerts, G. S. Kar (imec, C2N)
- **Link:** https://arxiv.org/abs/1904.10170 (journal not named on the page)
- **What they solved:** Measured how stray (offset) fields from the reference layers bias the free layer, so **the P and AP states are not equally stable** and do not switch equally easily. Tracked across 320 devices, 30–400 nm.
- **What they ignored or simplified:** Uniform magnetization assumed for the stray-field model; agreement with data only "satisfactory"; device vs film damping mismatch unexplained.
- **Parameters:** Device-level offset −38 mT for a 36 nm device (favoring AP); spread ±6 mT device to device; thermal noise ±3 mT; V_switch 0.24 V; film offset ~7 mT favoring P.
- **Why it matters to you:** The physical reason asymmetry is **per-cell and size-dependent**, not one global number. It also implies **retention** errors are directional (the less stable state decays first). Justifies giving each simulated cell its own ratio, drawn around a mean.

### B5. Neuromorphic Hebbian Learning with Magnetic Tunnel Junction Synapses (2023/2025)

- **Authors:** P. Zhou, A. J. Edwards, F. B. Mancoff, S. Aggarwal, S. K. Heinrich-Barna, J. S. Friedman
- **Link:** https://arxiv.org/abs/2308.11011 (later in *Communications Engineering*, Nature portfolio; that page did not load for me)
- **What they solved:** Real Everspin MTJs used as stochastic binary synapses for Hebbian learning.
- **What they ignored:** Only 8 devices, probe station, no CMOS; TMR, R_P and R_AP not reported.
- **Authors' own future work:** Integrate with CMOS periphery; scale up.
- **Parameters:** Switching probabilities **deliberately set** to 35% (AP→P) and 30% (P→AP) by tuning pulse voltage and width; ~90% simulated binarized-MNIST accuracy.
- **Why it matters to you:** Evidence from real devices that the two directions need **separate calibration** to reach a target probability. On your board, that is the case for two firmware parameters, not one.

### B6. Reliable and Energy Efficient MLC STT-RAM Buffer for CNN Accelerators (2020)

- **Authors:** M. Jasemi, S. Hessabi, N. Bagherzadeh
- **Link:** https://arxiv.org/abs/2001.08806 (no venue on the page)
- **What they solved:** In 2-bit MLC STT-RAM, only the "01"/"10" patterns are error-prone. Sign-bit protection plus data reformation (rotate or round weights to avoid those patterns) restores accuracy.
- **What they ignored or simplified:** Treats "00"/"11" as fully immune; **no retraining** (inference only); read disturb ignored.
- **Parameters:** Fault rate 1.5–2×10⁻²; VGG-16 and Inception-V3 on ImageNet; unprotected accuracy 0.97 → 0.69 and 0.88 → 0.74, recovered fully.
- **Why it matters to you:** Pattern-dependent (not uniform) errors in MRAM, fixed by **encoding**, not training. A good "encoding vs training" comparison point.

---

## Part C: Training and theory papers that frame the experiment

### C1. Towards Explainable Bit Error Tolerance of RRAM-Based BNNs (2020) and Bit Error Tolerance Metrics for BNNs (2021)

- **Authors:** S. Buschjäger, J.-J. Chen, K.-H. Chen, M. Günzel, C. Hakert, K. Morik, R. Novkin, L. Pfahler, M. Yayla (TU Dortmund)
- **Links:** https://arxiv.org/abs/2002.00909 and https://arxiv.org/abs/2102.01344 (the second is DATE 2021 Friday Workshop SLOHA)
- **What they solved:** Bit-flip training for BNNs with a straight-through estimator that does not overfit to the training error rate; a neuron-level tolerance metric T^b that tracks accuracy under errors.
- **What they ignored:** **Symmetric transient errors by assumption** ("reading a 0 as a 1 is as likely as the reverse"); stated as untested against asymmetric errors.
- **Authors' own limitations and future work:** The direct regularizer costs accuracy; T^b fails for small CNNs; future work is optimizing directly for T^b.
- **Parameters:** Flip rate 1–20% (training), 0–10% (evaluation); FashionMNIST FC 2048-2048-10 and CNN; CIFAR-10 CNN; Adam, lr 1e-3, batch 128; RRAM BER ~3.3% cited.
- **Why it matters to you:** The simplest BNN flip-training baseline, from the same family as Hirtzlin 2019 (Map #1). Their architectures are small enough for Colab.

### C2. From Arithmetic to Logic: Resilience of Logic and Lookup-Based NNs Under Parameter Bit-Flips (2026)

- **Authors:** A. T. L. Bacellar, S. Chemudupati, S. Nag, A. Seigler, L. K. John, P. M. V. Lima, F. M. G. França
- **Link:** https://arxiv.org/abs/2603.22770 (OpenReview-reviewed; venue not on the page)
- **What they solved:** Closed-form **bias + variance** decomposition of output error under independent bit flips, across FP, INT, binary and LUT networks. BNNs survive to ~10⁻³; FP collapses near 10⁻⁵.
- **What they ignored:** Symmetric independent flips only; stuck-at and correlated faults explicitly left to future work; MLP ablations only.
- **Authors' own future work:** "Structured hardware fault models"; larger architectures.
- **Why it matters to you:** Their expected error per bit is p(1 − 2b)V, so the sign of the drift depends on the stored bit. With **different p for each direction**, the bias term no longer cancels across a weight matrix. This gives you a ready-made analytic way to predict, before training anything, how much mean shift an asymmetric model adds per layer.

### C3. Robust Processing-In-Memory Neural Networks via Noise-Aware Normalization (2020)

- **Authors:** L.-H. Tsai, S.-C. Chang, Y.-T. Chen, J.-Y. Pan, W. Wei, D.-C. Juan (NTHU, Google Research)
- **Link:** https://arxiv.org/abs/2007.03230 (no venue on the page)
- **What they solved:** Recalibrating BatchNorm statistics on noisy activations (no retraining) recovers huge losses, e.g. ResNet-50 on ImageNet 0.40% → 74.54%.
- **What they ignored:** Their noise term has a non-zero mean (η0), but the paper never analyses biased versus unbiased noise separately. Gaussian weight noise only, no bit flips.
- **Authors' own limitations:** Needs a pass over training data; tested only on their own noise family.
- **Parameters:** σ_T = 0.2 η0, σ_S = 0.1; ResNet-34/50/101, WRN-50-2, MobileNetV2 on ImageNet; YOLOv3 on COCO; FCN on VOC.
- **Why it matters to you:** BN recalibration is the obvious **cheap fix for a mean shift**, which is exactly what asymmetric flips cause. Together with Bhattacharjee's BN-only recovery (Map #3), it could absorb most of the bias. If it does, that is still a publishable finding ("asymmetry matters, and a free fix handles it"), and it suits the board (gap D).

### C4. Brief pointers (checked, low relevance)

- **Roy, Wang, Raghunathan, "Evaluation of STT-MRAM as a Scratchpad for Training in ML Accelerators"**, https://arxiv.org/abs/2308.02024. Injects WER up to ~8×10⁻⁴ into mantissa bits only, since sign and exponent errors made training diverge. Symmetric, per-bit. Shows that **where** an error lands matters more than its rate.
- **Mishty & Sadi, "Designing Efficient and High-performance AI Accelerators with Customized STT-MRAM"**, https://arxiv.org/abs/2104.02199. Relaxed retention (Δ 12.5–39) for buffers; single combined BER, no direction. Useful only for Δ versus BER numbers.

---

## Comparison table (gap E round 1)

| # | Paper (year) | Memory | Error type | Asymmetric? | Training-based fix? | Real data? | Key number |
|---|---|---|---|---|---|---|---|
| A1 | Stutz et al. (2021/22) | SRAM | transient bit flips | Tested on 1 chip biased 0→1 | Yes (RandBET) | **Yes (2 chips)** | Generalizes "surprisingly well" |
| A2 | Dhingra et al. FARe (2024) | ReRAM | stuck-at | **Yes, SA0:SA1 = 9:1** | Yes | No | <1% loss at 5% density |
| A3 | Xiang et al. (2024) | ReRAM | SA1 only | One-way | Yes (drop-connect) | No | <2% loss at 10% SA1 |
| A4 | Mondal et al. (ITC India 2024) | Memristor | stuck-at | **Yes (sensitivity)** | Not known | Not known | Abstract only |
| B1 | Nguyen & Lee (2026) | STT-MRAM | write + read disturb + sensing | **Yes, P→AP worse** | No (coding) | No | Z-channel read disturb |
| B2 | Le et al. (2025) | STT-MRAM | write | **Yes, ~100×** | No (coding) | No | p1 1.02e-4 vs p0 1e-6 |
| B3 | Cho & Gupta (2022+) | STT / SOT / VSH | read disturb | **One-way, device-dependent** | No | No | STT: AP→P only; SOT: P→AP only |
| B4 | Devolder et al. (2019) | pMTJ | stray field offset | **Per-cell, size-dependent** | n/a | **Yes (320 devices)** | −38 mT ± 6 mT |
| B5 | Zhou et al. (2023) | MTJ (Everspin) | stochastic switching | Tuned per direction | n/a | **Yes (8 devices)** | 35% vs 30% |
| B6 | Jasemi et al. (2020) | MLC STT-RAM | pattern-dependent | **Yes (01/10 only)** | No (encoding) | No | 0.69 → 0.97 recovered |
| C1 | Buschjäger et al. (2020/21) | RRAM BNN | transient flips | No (stated) | Yes | No | flips 1–20% |
| C2 | Bacellar et al. (2026) | generic | independent flips | No (bias term derived) | No | No | BNN OK to ~1e-3 |
| C3 | Tsai et al. (2020) | analog PIM | Gaussian, non-zero mean | Mean shift not analysed | BN recalibration | No | 0.4% → 74.5% |

---

## What this round changes about gap E

### Already done by others (so not your contribution)

- Asymmetric **stuck-at** fault models and fault-aware training for **RRAM** (A2, A3, A4).
- A check that RandBET copes with **one mildly biased SRAM chip** (A1).
- **Coding** fixes for asymmetric MRAM channels (B1, B2, B6), without neural networks.

### Still open (candidate questions, not a locked hypothesis)

- **E1. Strength of asymmetry.** At the same average BER, how does accuracy change as the ratio p(AP→P) / p(P→AP) goes from 1/100 to 100? Is there a threshold where symmetric flip training (RandBET, Hirtzlin-style) stops generalizing? The MTJ literature gives at least 30× (Ray) and ~100× (Le et al.), in **opposite** directions.
- **E2. Realism ladder.** Which ingredient hurts most: directional ratio, per-cell log-normal WER (Imamura), back-hopping cells (Devolder, Yuan), or one-way read disturb (Cho & Gupta, Nguyen & Lee)? Nobody has stacked these into one model for NN evaluation.
- **E3. Free fixes versus training.** Can a zero-cost fix absorb the bias: choosing which MTJ state means +1 (per layer), BN recalibration (C3, Map #3), or a mean-correction term? If yes, robust training may be unnecessary for this error type. That is a useful result in itself.
- **E4. Binary versus multi-bit.** In a binary MTJ weight, one flip is a full sign change; in an 8-bit weight, it is one bit. Does asymmetry matter more for BNNs (the MTJ-natural case) than for the 8-bit networks Stutz tested?

**A reviewer-proof control to plan for:** always compare models at **equal average BER**, and always include the "pick the better state mapping" baseline. Otherwise a reviewer can argue the effect is only a higher error rate in disguise.

---

## Part D: What a Colab-only first experiment would need

*Planning only, no code yet (per your workflow). Compute numbers are my own rough estimates, not from a paper.*

### D1. Resources

| Item | Choice | Cost |
|---|---|---|
| Compute | Google Colab free tier (T4 GPU, sessions up to a few hours) | Free |
| Framework | PyTorch. Inject flips with forward hooks or a custom binarize layer. AIHWKit (Map #1) isn't needed for binary flips, but helps later for analog readout noise | Free |
| Baseline code | RandBET: https://github.com/davidstutz/random-bit-error-robustness (verified to exist; check its license and how easily it adapts to BNNs) | Free |
| Storage | Google Drive for checkpoints and result CSVs | Free (15 GB) |

### D2. Models and datasets (start small)

| Tier | Model | Dataset | Why | Rough T4 training time |
|---|---|---|---|---|
| 1 | BNN MLP (784-2048-2048-10, as in C1) | MNIST, FashionMNIST | Hirtzlin and Buschjäger comparability | minutes per run |
| 2 | Small binary CNN (C1's CIFAR net or a binary VGG-small) | CIFAR-10 | Standard BNN benchmark | ~20–40 min per run |
| 3 (optional) | 8-bit / 4-bit ResNet-20 | CIFAR-10 | Direct comparison with RandBET's setting (E4) | ~30–60 min per run |

**Budget trick:** train each method **once** per error setting, then evaluate on many sampled "chips". Evaluation is cheap; retraining for every grid point is not.

### D3. Error-model ladder (each step adds one ingredient)

| Model | What changes | Parameter values to sweep | Source |
|---|---|---|---|
| M0 Symmetric | Uniform flip rate p | p = 0.1%, 1%, 3%, 5% | Hirtzlin (Map #1), Stutz |
| M1 Directional | p(AP→P) = r · p(P→AP), mean BER held equal to M0 | r = 1/100, 1/30, 1/3, 1, 3, 30, 100 | Ray 2604.22574 (~30×), Le 2025 (~100×), Nguyen & Lee 2026 (opposite direction) |
| M2 + per-cell spread | Each cell gets its own WER from a log-normal around the M1 mean | σ of ln(WER) swept, e.g. 0.5–2 (fit to Imamura's figures) | Imamura 2209.13828 |
| M3 + back-hopping cells | A small fraction of cells have a high error **floor** in one direction | fraction 0.1–5%; floor ~1.5% | Devolder 2006.05108, Yuan DATE 2023 |
| M4 + read disturb | One-way flip per read, separate direction from write | 10⁻⁶–10⁻³ per read; STT: AP→P, SOT: P→AP | Cho & Gupta 2306.05219; Nguyen & Lee 2026 |

Two more switches apply to every model:

- **State mapping:** +1 stored as P, or +1 stored as AP (tests E3 for free).
- **Frozen vs resampled:** inference-only weights are written once, so errors are frozen per "chip". Sample about 50–100 chips per setting and report mean, standard deviation and worst 5%.

### D4. Methods to compare

| Method | Type | Source | Practicality |
|---|---|---|---|
| Plain training | Baseline | n/a | Easy |
| Symmetric flip training (Hirtzlin / Buschjäger style) | Training | Map #1, C1 | Easy |
| RandBET (+ weight clipping) | Training | Stutz, code above | Medium (adapt to BNN) |
| Margin loss (MCEL) | Training | 2603.05048 (Map #7) | Check whether code exists |
| Drop-connect | Training | A3 | Easy |
| **Matched training** (train on the M1–M4 model itself) | Upper bound | This plan | Easy, but tests overfitting risk (Stutz's PATTBET warning) |
| Best state mapping | Free fix | B2's idea, applied to NNs | Trivial |
| BN recalibration | Free fix | C3, Map #3 | Easy |

Feng's STE method (2508.11940), CRAFT and NFT can be added later. Check code availability before committing.

### D5. Measurements and figures that would make a paper

1. **Accuracy vs asymmetry ratio r at fixed mean BER**, one curve per method. This is the core figure for E1.
2. **Realism-ladder bar chart (M0 → M4)** for the best method: which ingredient costs the most (E2).
3. **Free fixes vs training** table: accuracy recovered per unit of cost (E3).
4. **Predicted vs measured mean shift per layer**, using C2's bias formula. Cheap, and adds a bit of theory.
5. **Binary vs 8-bit** at the same ratio (E4), if time allows.

### D6. What Colab cannot show (and where the board comes in later)

- Real analog readout: op-amp offset, ADC noise, mux R_on. This is gaps A and D.
- Real firmware write timing. The board can apply the M1–M4 model in its write logic (gaps A + E combined, Map #7), so the same trained networks can later be re-tested on hardware.

---

## Part E: Feeding RQ3 of the locked-in gap F study

*Added 11 Dec 2026 after the gap F lock-in (docs/gap-F-lock-in.md). RQ3 there asks whether asymmetric MTJ write errors hurt a closed-loop G&CNET more than symmetric ones at equal total rate. Everything in this part is **my reasoning**, not a claim from a paper, unless a source is named.*

### E-1. One error model, two kinds of network

The gap E error model must work on two very different weight formats:

| | Classifier track (Part D) | G&CNET track (gap F RQ3) |
|---|---|---|
| Network | BNN MLP / small binary CNN | 3 × 128 softplus MLP, ~34k parameters (Origer & Izzo 2404.16908) |
| Weight storage | 1 MTJ state per weight (sign) | Multi-bit weights **bit-sliced** onto binary MTJs, on a differential pair or against a reference column |
| What one flip does | Full sign change | Changes one bit-slice; MSB flips dominate |
| Metric | Accuracy (mean, worst 5%) | Closed-loop final position and velocity error over 500 start states, plus open-loop loss (RQ1) |
| BatchNorm present? | Usually yes | **Usually no** |

So the error model should act on **stored cell states**, not on weights. It should take the array of target states (P or AP) plus per-cell parameters and return the corrupted states, then the network's own decoder rebuilds the weights. That way M0–M4 from Part D apply unchanged to both tracks.

### E-2. Three modelling decisions that change the answer

1. **The programming protocol decides which errors can happen.** If the array is first reset to all-P and only AP cells are then written, the only write errors are **failed P→AP writes** (cells meant to be AP stay P). AP→P errors appear only if cells are rewritten from an earlier AP state. "Asymmetric WER" therefore turns into "errors only on cells meant to be AP" under a reset-then-write protocol. State the protocol in the paper and test at least two (reset-then-write, and direct overwrite of random previous contents).
2. **"Equal average BER" must be computed over the actual stored bits.** With per-direction rates, the average error depends on how many cells hold each state, which depends on the weights and the bit-slicing. For a fair symmetric vs asymmetric comparison, match the realised average flip rate on the actual weight map, not the nominal rates.
3. **Differential encoding may cancel part of the bias.** If each weight is stored as G+ − G−, and most slices in one of the two columns are zero, a dominant 0→1 error adds roughly equal amounts to both columns, so the **mean** shift partly cancels while the variance stays. Single-ended storage against a fixed reference column gets no such cancellation. Whether asymmetry becomes a bias in the G&CNET therefore depends on the encoding, so make the encoding an explicit variable (differential vs reference column).

### E-3. Cheap fixes for a network without BatchNorm

BN recalibration (C3, Map #3) is unavailable in a standard G&CNET, so the "free fix" arm of RQ3 needs substitutes:

- **State-mapping choice:** decide which MTJ state stores a 1, per layer or per bit-slice, so fewer cells sit in the error-prone target state (the NN version of B2's sparse coding).
- **Bias re-estimation:** after programming, re-fit only the layer bias vectors (held in digital registers) on a small calibration set of states. This is the regression analogue of BN re-tuning.
- **Column offset subtraction:** measure each column's output on a zero input and subtract it digitally. This is cheap and matches the calibration ideas in Map #3 (Mohan 2103.02651).
- **Output low-pass filter:** already proposed as future work by Rudge (2509.02369). It smooths noise but **cannot remove a constant bias**, which is exactly why asymmetric errors are worth separating from symmetric ones in closed loop (prediction P3 in gap-F-lock-in.md).

### E-4. What gap E hands to the gap F simulation

| Item | Value or range | Source |
|---|---|---|
| Direction ratio r = p(AP→P)/p(P→AP) | 1/100 … 100 (sweep both ways) | Ray 2604.22574 (~30×, AP→P worse); Le 2025 (~100×, P→AP worse) |
| Per-cell spread | log-normal WER around the direction mean | Imamura 2209.13828 |
| Back-hopping cells | 0.1–5% of cells with an error floor ~1.5% in one direction | Devolder 2006.05108; Yuan DATE 2023 |
| Read disturb | one-way, 10⁻⁶–10⁻³ per read; STT AP→P, SOT P→AP | Cho & Gupta 2306.05219; Nguyen & Lee 2026 |
| Symmetric baseline | same realised average rate; Rudge's symmetric stuck-at sweep as an external anchor | Rudge 2509.02369 |
| Robust-training baseline | RandBET-style symmetric flip injection during imitation training | Stutz 2006.13977 / 2104.08323 |
| Encoding variables | differential vs reference column; state mapping; programming protocol | E-2 above |

### E-5. What this means for the order of work

- The **G&CNET track is the priority**, since gap F is locked in. The BNN classifier track (Part D) becomes a quick sanity check on MNIST, run first because it trains in minutes and catches bugs in the error model before the slow closed-loop runs.
- Do RQ3 only after the RQ1 + RQ2 pipeline (expert data, closed-loop propagation) works. Gap E can prepare the error-model specification and its test cases in the meantime.

---

## Search strings for the next gap E round

- Scholar: `"write error rate" "P to AP" "AP to P" measured STT-MRAM array statistics`
- Scholar: `"read disturb" STT-MRAM "binary neural network" accuracy`
- arXiv: `all:("bit error" AND "neural network" AND (asymmetric OR "Z-channel"))`
- Scholar: `"fault-aware training" "stuck-at" ratio SA0 SA1 transient comparison`
- Scholar: `"state assignment" OR "weight mapping" MRAM "binary neural network" error asymmetry`
- Scholar: `"On the Asymmetry of Stuck-at Fault Sensitivity in Memristive Neural Architectures"` (to get the full text of A4)

---

## Sources opened this round

- https://arxiv.org/abs/2104.08323
- https://arxiv.org/abs/2401.10522
- https://arxiv.org/abs/2404.15498
- https://digitalcommons.isical.ac.in/conf-articles/884
- https://doi.org/10.3390/s26051442 (https://www.mdpi.com/1424-8220/26/5/1442)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC12251944/
- https://arxiv.org/abs/2306.05219
- https://arxiv.org/abs/1904.10170
- https://arxiv.org/abs/2308.11011
- https://arxiv.org/abs/2001.08806
- https://arxiv.org/abs/2002.00909
- https://arxiv.org/abs/2102.01344
- https://arxiv.org/abs/2603.22770
- https://arxiv.org/abs/2007.03230
- https://arxiv.org/abs/2308.02024
- https://arxiv.org/abs/2104.02199
- https://github.com/davidstutz/random-bit-error-robustness
