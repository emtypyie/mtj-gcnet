# MTJ Crossbar Literature Map #4: Real Write-Error Numbers, Real MTJ Arrays, ADC Design

*Compiled 11 Dec 2026. Every link was opened and read. Numbers come from the papers' text, so check them against the PDF before you cite them. Gap letters A–E refer to Maps #1–#3.*

---

## Part A: Write-error numbers you can actually inject

### 1. Pulse Shaping to Mitigate the Impact of Device Imperfections in Field-Free Switching Using Combined Spin-Orbit and Spin-Transfer Torques

- **Authors:** K. Ray, J. Vigier, S. Martin, C. Bouard, N. Lefoulon, M. Drouard, G. Gaudin
- **Link:** https://arxiv.org/abs/2604.22574
- **Venue and year:** The page names *IEEE Magnetics Letters* and its header says vol. 11 (2020). But the paper cites 2023 and 2025 work, and the arXiv number points to April 2026. **The year is unclear, so check it before citing.**
- **What they solved:**
  - Measured STT backhopping and **asymmetric write errors** in real field-free SOT+STT MTJs.
  - Explained them with a coupled macrospin model.
  - Showed that pulse shaping (a 1 ns plateau, then a 9 ns linear decay) cuts WER by at least 10× in both directions.
- **What they ignored or simplified:**
  - Macrospin model only. The reference-layer tilt (30°) and coupling values were chosen by hand to match the data.
  - Simulated 30 nm devices versus measured 65 nm devices. No error bars or sample sizes for the measured WER.
- **Authors' own limitations and future work (clues):**
  - Reduce interlayer coupling and improve pinning.
  - Explore the SOT+STT pulse-parameter space systematically.
- **Parameters:**
  - **Measured WER with a 10 ns rectangular STT pulse: 0.003 for P→AP and 0.09 for AP→P, about a 30× asymmetry**
  - AP→P threshold shifted by about 0.4 V
  - With an assist field and 5 ns pulses: WER under 1e-5 in both directions
  - TMR **63%**; 65 nm MTJ on a 130 nm SOT track; 100 write attempts per condition
  - Product targets: WER under 1e-9 with ECC, or 1e-18 without
- **Why it matters to you:** This is the per-direction number gap E needed. Real devices can fail about 30× more often in one direction, so the weight errors are biased, not symmetric noise.

### 2. Distribution of Write Error Rate of STT-MRAM Caused by a Distribution of Junction Parameters (2022)

- **Authors:** H. Imamura, H. Arai, R. Matsumoto (AIST)
- **Link:** https://arxiv.org/abs/2209.13828 (submitted to *J. Magn. Magn. Mater.*)
- **What they solved:**
  - With small, normally distributed spreads in RA and anisotropy, **WER is log-normally distributed across an array**.
  - Gives closed-form expressions for that distribution.
  - Shorter pulses shrink the cell-to-cell spread in WER.
- **What they ignored or simplified:**
  - Macrospin and Fokker–Planck simulation only.
  - One switching direction only. Only a 1% parameter spread.
- **Authors' own limitations and future work (clues):**
  - The analytical model and the simulation disagree on either side of about 6 ns. The analysis assumes WER is much less than 1.
- **Parameters:**
  - Δ = 60; Jc 10 MA/cm²; diameter 40 nm; RA 10 Ω·µm²
  - Pulse widths of 5, 10 and 20 ns. The current needed for WER = 1e-6 is J = A/tp + B, with A = 3.1e11 C/m² and B = 8.8e10 A/m².
  - **Coefficient of variation of WER: 0.49 at 10 ns, falling to 0.065 at 1 ns** (with a 1% spread in K)
- **Why it matters to you:** It gives a recipe for realistic per-cell error rates. Each cell gets its own WER drawn from a log-normal, rather than one global BER. Combined with paper 1, the injection model becomes log-normal per cell and asymmetric per direction.

---

## Part B: Real MTJ arrays, and what they still skip

### 3. Measurement-Driven Neural-Network Training for Integrated Magnetic Tunnel Junction Arrays (2023/24)

- **Authors:** W. A. Borders, A. Madhavan, M. W. Daniels, et al. (NIST, Western Digital)
- **Link:** https://arxiv.org/abs/2312.06446 (v2, May 2024)
- **What they solved:**
  - Measured **20,000 real MTJs** (a 100×200 2T-1R array in 180 nm CMOS, 36 dies).
  - Showed that training against random defect maps ("statistics-aware" training) gives one set of weights that works across dies, instead of retraining for each chip.
- **What they ignored or simplified:**
  - **The matrix-vector multiply was done in software from measured conductances.** Parallel analog readout would have needed 100 source-measure channels, so there is **no real analog readout chain**: no TIA, ADC, offset or IR drop in the network results.
  - Cycle-to-cycle variation is ignored. Only layer-1 defects are modelled. Only shorted devices are in the defect model.
  - A tiny task: MNIST downscaled to 10×10, a 100-90-10 network with ternary weights.
- **Authors' own limitations and future work (clues):**
  - Deeper networks, and defects in every layer.
  - The best defect density for a given layer size. Better optimizers.
  - **The low on/off ratio and line resistance of MTJs limit crossbar size.**
- **Parameters:**
  - Pass criteria: R_P ≥ 6 kΩ, R_AP < 30 kΩ, TMR > 60%; 50 nm pillars
  - Write ±0.75 V; read 100 mV
  - Yield 99.2% (σ 0.65%). **Shorted devices read 100 Ω–1 kΩ.** "Subpar" devices read 1–12 kΩ.
  - Cycle-to-cycle variation in the P state under 5% (about 200 Ω)
  - Error rates: software about 4%; ideal crossbar 4.3%; hardware-aware 5.2%; statistics-aware within about 2% of software
- **Why it matters to you:** **This is the strongest evidence for gap A.** A top lab with a real MTJ array still did the MAC in software because parallel analog readout was impractical. A cheap mux, TIA and ADC board that emulates these measured statistics (including shorts, which a 470 Ω resistor can stand in for) fills exactly that hole.

### 4. StoX-Net: Stochastic Processing of Partial Sums for Efficient In-Memory Computing DNN Accelerators (2024)

- **Authors:** E. G. Rogers, S. S. Mugdho, K. K. Gupte, C. Wang (Iowa State)
- **Link:** https://arxiv.org/abs/2407.12378
- **What they solved:**
  - Turns stochastic switching from a defect into a tool. A stochastic SOT-MTJ plus an inverter **replaces the ADC** on each column and outputs one random bit with probability tanh(α·x). Averaging several samples recovers precision.
  - Reports up to 22× energy, 30× latency and 142× area savings against ADC-based designs.
- **What they ignored or simplified:**
  - Simulation only (LLG model, then Accelergy/Timeloop). Switching probability is an idealized tanh curve.
  - No device-to-device spread in the converter MTJs.
- **Authors' own limitations and future work (clues):**
  - Accuracy drops for large arrays. Energy and latency grow linearly with the number of samples.
  - The first layer depends on multi-sampling.
- **Parameters:**
  - R_P 180 kΩ; R_AP 970 kΩ; TMR 4.4 (440%); reference 435 kΩ; write current up to ±100 µA
  - 256-row baseline (128 for MNIST); 1 to 8 samples
  - ResNet-20 on CIFAR-10: 84.3% with 1 sample, 86.6% with 8 (reference 85.4%)
- **Why it matters to you:** It suggests a cheap option for the board: a comparator followed by firmware random sampling stands in for the stochastic-MTJ ADC. Nobody has tested how real comparator offset and noise change this. It's a side angle on gap B.

---

## Part C: How many ADC bits, and where to clip

### 5. Compute SNR-Optimal Analog-to-Digital Converters for Analog In-Memory Computing (2025)

- **Authors:** M. Kavishwar, N. Shanbhag (UIUC)
- **Link:** https://arxiv.org/abs/2507.09776
- **What they solved:**
  - Choosing ADC clipping thresholds to maximize compute SNR, rather than the ADC's own signal-to-quantization noise, **saves about 3 ADC bits**. They also give an algorithm (CACTUS) to find the thresholds.
- **What they ignored or simplified:**
  - **SRAM only** (28 nm, capacitive).
  - The authors say eNVM such as MRAM would need more complex models.
  - No NN: random binary vectors only. Simulation only.
- **Authors' own limitations and future work (clues):**
  - Uniform ADCs only. The search is restricted to a candidate set.
  - Possible extensions: other approaches and task-aware ADCs.
- **Parameters:**
  - N = 128 and 256; ADC noise σ 0.5–1 mV
  - At N = 256: about 6 dB better compute SNR, or 3 fewer bits. More than 20 dB gain at fixed precision in some cases.
- **Why it matters to you:** On an ESP32 the ADC clipping range is just a software setting. Testing compute-SNR-optimal clipping for MTJ-like contrast (about 2) on real hardware is cheap, and the authors flag eNVM as untested. That fits gap C.

---

## Supporting reads

- **Compute SNR-boosted 22 nm MRAM-based In-memory Computing Macro using Statistical Error Compensation** (S. K. Roy, H. M. Ou, …, N. Verma, P. K. Hanumolu, N. R. Shanbhag, ESSCIRC 2023). Princeton record: https://collaborate.princeton.edu/en/publications/compute-snr-boosted-22-nm-mram-based-in-memory-computing-macro-us/. **Open access not confirmed.**
  - An MRAM IMC macro with **offset-compensating current sensing** and a statistical error compensation block. It gains 2.7–6 dB in compute SNR. ResNet-20 on CIFAR-10 goes from 74.8% to 82.0%.
  - It confirms that offset matters in real MRAM silicon (the batch 3 offset point).
  - To find a free copy, search Google Scholar for: `"Compute SNR-boosted 22 nm MRAM-based In-memory Computing Macro"`, then try "All versions" or the authors' pages.
- **PR-CIM: a Variation-Aware BNN Framework for Process-Resilient CIM** (Le, Pham, Nguyen, Chang, 2021). https://arxiv.org/abs/2110.09962. SRAM, not MRAM. Variation-aware training lifts VGG-9 on CIFAR-10 from about 10% to 87.76% under 65 nm process variation. Useful as a method template for log-normal cell-current variation.

---

## Comparison table (batch 4)

| # | Paper (year) | Topic | Device | Key R / TMR | Array | Readout | Real hardware? | NN | Key number |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Ray et al. (year unclear) | Per-direction WER | SOT+STT MTJ | TMR 63% | single devices | n/a | **Yes (devices)** | No | **P→AP 0.003 vs AP→P 0.09** |
| 2 | Imamura et al. (2022) | WER spread across array | STT macrospin | RA 10 Ω·µm², Δ 60 | n/a | n/a | No | No | WER log-normal; CV 0.49 at 10 ns |
| 3 | Borders et al. (2023/24) | Real MTJ array + training | STT MTJ, 2T-1R | R_P ≥ 6 kΩ, R_AP < 30 kΩ, TMR > 60% | 100×200 (20k) | **MAC done in software** | **Yes (array)** | 100-90-10 / MNIST 10×10 | within ~2% of software |
| 4 | Rogers et al. (2024) | Stochastic MTJ as ADC | SOT-MTJ | 180 / 970 kΩ, TMR 440% | 128–256 rows | 1-bit stochastic | No | ResNet-20 / CIFAR-10 | 86.6% with 8 samples |
| 5 | Kavishwar & Shanbhag (2025) | ADC clipping for compute SNR | SRAM | n/a | N = 128–256 | uniform ADC | No | No | about 3 fewer ADC bits |

---

## Updates to the candidate gaps

- **Gap A (MTJ-faithful PCB emulator). Now the best-supported gap.** NIST (paper 3) measured a real 20k-MTJ array but computed the MAC in software, because a parallel analog readout was impractical. Their measured statistics (R_P ≥ 6 kΩ, R_AP < 30 kΩ, shorts at 100 Ω–1 kΩ, 99.2% yield, under 5% cycle-to-cycle variation) give you a **published, real-device spec to build the board to.**
- **Gap E (biased MTJ errors and training). Now quantified.** The injection model can be per cell and per direction: each cell's WER drawn from a log-normal (paper 2), with AP→P failing about 30× more than P→AP (paper 1). That can be tested in Colab for free, and on the board via the MCU's write logic.
- **Gap C (boundary map and ADC).** Two cheap, untested knobs to add: ADC clipping chosen for compute SNR (paper 5, never tried on eNVM), and offset compensation (Roy et al., ESSCIRC 2023).
- **Side angle on gap B:** a comparator plus MCU random sampling as a stand-in for a stochastic-MTJ ADC (paper 4). Nobody has measured how real comparator offset and noise affect it.

---

## Where the gaps stand after 4 batches

| Gap | Evidence strength | Main sources | Hardware needed |
|---|---|---|---|
| A: MTJ-faithful PCB emulator | **Strong** | Ng 2026, Borders 2023/24, Roy 2022 | PCB + ESP32 |
| B: Low TMR + stochastic writes together | Medium | Hirtzlin 2019, Liu 2025, CRAM-ER 2026 | PCB + firmware |
| C: Map of TMR, rows active and ADC bits | Strong | Roy 2022, STRIDe 2026, Kavishwar 2025 | PCB |
| D: Fixes calibrated on hardware | Medium | Rasch 2023, Bhattacharjee 2023 | PCB + laptop |
| E: Biased MTJ errors vs noise-aware training | **Strong, and cheapest** | Feng 2025, Ray, Imamura 2022 | Laptop / Colab only |

*Still exploratory. Gaps A, C and E can also be combined: E can be done in software first, and A/C reuse the same board.*

---

## Search strings for batch 5 (not yet run)

- Scholar: `"statistics-aware training" OR "defect-aware training" MRAM crossbar`
- Scholar: `ESP32 ADC nonlinearity calibration characterization` (to understand your own ADC)
- arXiv: `all:"analog multiplexer" AND all:crossbar AND all:"on-resistance"`
- Scholar: `"backhopping" STT-MRAM "write error rate" measured asymmetry`
