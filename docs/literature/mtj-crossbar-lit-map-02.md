# MTJ Crossbar Literature Map #2: Readout Limits, Noise-Aware Training, Low-Cost Analog Hardware

*Compiled 11 Dec 2026. I opened every link while compiling. Numbers come from the papers' text, so check them against the PDF before you cite them. This builds on Map #1 (mtj-crossbar-lit-map-01.md); the gap letters A–D below refer to that file.*

---

## Part A: How much precision a low-TMR crossbar readout can deliver

### 1. Fundamental Limits on the Computational Accuracy of Resistive Crossbar-based In-memory Architectures (2022)

- **Authors:** S. K. Roy, A. Patil, N. R. Shanbhag (UIUC)
- **Link:** https://shanbhag.ece.illinois.edu/publications/ISCAS-2022-Crossbar-Limits.pdf (free PDF on the author's site)
- **Venue:** ISCAS 2022. That comes from the file name only and isn't printed on the page. To confirm it, search Google Scholar for: `"Fundamental Limits on the Computational Accuracy of Resistive Crossbar-based In-memory Architectures"`
- **What they solved:**
  - An analytical model of compute SNR for MRAM, ReRAM and FeFET crossbars, checked against 22 nm SPICE.
  - The accuracy limit of a crossbar is set by the **on/off contrast** of the device, not by its absolute resistance. SNR stops improving once the contrast reaches about 12–15.
  - There is an optimal sensing resistance where ADC clipping and quantization noise balance.
- **What they ignored or simplified:**
  - Binary devices with Gaussian noise. Thermal noise and IR drop are not modelled separately.
  - No write or switching errors: the weights are assumed correctly programmed.
  - Simulation only.
- **Authors' own limitations and future work (clues):**
  - The authors say the framework extends to other devices and architectures.
  - The missing pieces (thermal noise, IR drop, real TIA behaviour) are the natural follow-ups.
- **Parameters:**
  - **MRAM: R_on 3 kΩ, on/off contrast about 2** (about 100% TMR). ReRAM: 25 kΩ, contrast about 12. FeFET: 1 MΩ, contrast about 1000.
  - Conductance variation σ/μ 4%; DAC mismatch 4%
  - **MRAM needs at least 6-bit ADCs.** Its SNR peaks at about **N ≈ 500 rows**. ReRAM and FeFET get about 5 dB more SNR.
  - ResNet-20 on CIFAR-10 (5-bit inputs, ternary weights): 84.94% fixed-point baseline; the SNR-optimal design comes within about 1%.
- **Why it matters to you:** This is a closed-form equation for the gap C boundary map. A discrete board with 3 kΩ and 6 kΩ resistors could test it directly.

### 2. A Nonvolatile Compute-in-Memory Macro Using Voltage-Controlled MRAM and In Situ Magnetic-to-Digital Converter (2023)

- **Authors:** V. K. Jacob, J. Yang, H. He, P. Gupta, K. L. Wang, S. Pamarti (UCLA)
- **Link:** https://doi.org/10.1109/JXCDC.2023.3258431 (IEEE JxCDC is an open-access journal; DOAJ record: https://doaj.org/article/52575418b4414324aa33466eabe35918)
- **What they solved:**
  - A different fix for low TMR from Cai et al. (Map #1). A magnetic-to-digital converter in every row turns each stored MTJ state into a full CMOS logic level. The MAC then runs on switched capacitors, so TMR no longer limits it.
  - They claim 256 rows active at once with under 1 LSB error, 1.5× the energy efficiency of SRAM CIM and 2× its density.
- **What they ignored or simplified:**
  - Schematic and layout in 28 nm only, with no silicon.
  - The abstract reports no NN accuracy numbers.
  - Uses voltage-controlled MTJs (VC-MTJ), not standard STT.
- **Authors' own limitations and future work (clues):**
  - Not stated in the abstract. Read the PDF's conclusion.
- **Parameters:**
  - VC-MTJ has about 10× lower write energy and switching time than STT-MRAM. 256 rows active.
- **Why it matters to you:** It shows a design trade. You can "digitize at the cell" (this paper) or "sum in analog" (Cai et al., STRIDe). A board could compare the two directly.

### 3. CRAM-ER: Error-Resilient Spintronic Computational RAM for Scalable In-Memory Computation (2026)

- **Authors:** S. S. Mugdho, Y. Lv, M. S. Hasan, J.-P. Wang, B. Dixit, C. Wang
- **Link:** https://arxiv.org/abs/2606.02781 (author preprint, accepted to GLSVLSI '26)
- **What they solved:**
  - Logic inside STT-MRAM arrays is error-prone. A partial CMOS adder tree, error correction on the final carry, and error-aware fine-tuning recover near-baseline accuracy.
- **What they ignored or simplified:**
  - A gate-level probabilistic model in PyTorch, with no silicon. Device-to-device variation is not analysed.
  - Unsigned 4-bit integers only, and only two networks have accuracy results.
- **Authors' own limitations and future work (clues):**
  - The adder tree costs area.
  - The best energy numbers assume a projected device with faster, lower-energy writes.
- **Parameters:**
  - **TMR 133%; R_P 3.15 kΩ** (so R_AP is about 7.3 kΩ, my derivation)
  - Δ = 47; Vc0 0.155 V; diameter 45 nm; 3 ns write pulse; error rate 2e-6 at 133% TMR
  - 1024×64 macro
  - LeNet-5 on MNIST: 98.65% baseline, **25.5% with raw CRAM**, 98.26% with the fixes. ResNet-20 on CIFAR-10: 89.77% baseline, 89.08% with the fixes.

---

## Part B: Training networks to survive the noise

### 4. Hardware-Aware Training for Large-Scale and Diverse Deep Learning Inference Workloads Using In-Memory Computing-Based Accelerators (2023)

- **Authors:** M. J. Rasch et al. (IBM Research)
- **Link:** https://doi.org/10.1038/s41467-023-40770-4 (*Nature Communications* 14:5282, an open-access journal)
- **What they solved:**
  - A single hardware-aware retraining step per model (not per chip) closes the analog accuracy gap from 11.3% to 1.1% on average across 11 networks: CNNs, BERT, LSTMs and RNN-T.
- **What they ignored or simplified:**
  - The noise model is calibrated on **PCM** devices, not MTJs. Noise is Gaussian, and IR drop is an average-current approximation.
  - **Simulation only.**
- **Authors' own limitations and future work (clues). These line up closely with gap D:**
  - They call for **hardware verification**.
  - They call for **chip-in-the-loop compensation**.
  - They suggest redrawing noise several times per mini-batch, using several device pairs per weight, and **extending the model to other memory types**.
- **Parameters:**
  - 8-bit ADC and DAC by default (DAC can drop to 6 bits); 512×512 tiles
  - 5 of 11 models reach iso-accuracy (above 99% normalized) after 1 hour of drift.
- **Note:** This is the paper behind AIHWKit (Map #1, supporting reads), so its noise model is the one to compare yours against.

### 5. Extending Straight-Through Estimation for Robust Neural Networks on Analog CIM Hardware (2025)

- **Authors:** Y. Feng, W. Zhou, Y. Lyu, Y. Zhang, Z. Liu, N. Wong, W. Kang (Beihang, HKU)
- **Link:** https://arxiv.org/abs/2508.11940
- **What they solved:**
  - A realistic noise model runs in the forward pass, while the backward pass uses a simple straight-through gradient.
  - Accuracy rises by up to 5.3% on CIFAR-10 (VGG and ResNet), training memory drops by about 38%, and training runs about 1.9× faster.
- **What they ignored or simplified:**
  - No hardware validation.
  - The noise is a generic lognormal "level" (1, 2 or 3), with no σ or ADC-bit values.
- **Authors' own limitations and future work (clues):**
  - **The method assumes zero-mean noise.** The authors admit that noise with a non-zero mean breaks the approximation.
  - This matters for MTJs. Write errors are often asymmetric (P→AP fails at a different rate from AP→P), which gives biased, non-zero-mean weight errors.
- **Parameters:**
  - int8 inputs and weights; VGG-8, VGG-11, ResNet-18 and ResNet-20 on CIFAR-10; BERT and GPT on Shakespeare

---

## Part C: Precedent for low-cost discrete analog ML hardware

### 6. Machine Learning Without a Processor: Emergent Learning in a Nonlinear Electronic Metamaterial (2023/24)

- **Authors:** S. Dillavou, B. D. Beyer, M. Stern, M. Z. Miskin, A. J. Liu, D. J. Durian (UPenn)
- **Link:** https://arxiv.org/abs/2311.00537 (v2, April 2024)
- **Journal version:** I didn't confirm a journal version on the page. To find one, search Google Scholar for: `"Machine learning without a processor" Dillavou`
- **What they solved:**
  - A network of 32 "twin" MOSFET edges built from discrete parts, with a 22 µF gate capacitor on each edge. It **trains itself in analog** (Coupled Learning) on XOR and nonlinear regression, with no computer in the loop.
- **What they ignored or simplified:**
  - Tiny tasks (4 or 8 data points). No standard datasets and no crossbar MAC.
- **Authors' own limitations and future work (clues):**
  - Bias in the update circuits sets an error floor. Long training pushes gates to extreme voltages.
  - The network may not be deep enough. The reported training times leave out the time spent switching between data points.
  - Next steps they name: microfabrication and edge sensors.
- **Why it matters to you:** This is strong precedent that a cheap board of discrete parts can produce a publishable, widely covered result in analog ML. The paper is about physics and learning rules, not MTJs or crossbar MACs, so it doesn't overlap with your angle.

---

## Supporting reads (verified)

- **A CMOS-integrated spintronic compute-in-memory macro for secure AI edge devices** (Chiu et al., TSMC and NTHU, *Nature Electronics* 6, 2023). https://www.nature.com/articles/s41928-023-00994-0. **Not open access** (subscription). A 6.6 Mb STT-MRAM CIM macro in 22 nm, 30.1–68.0 TOPS/W, ResNet-20 on CIFAR-10 and CIFAR-100. This is the state of the art in real silicon. To find a free version, search Google Scholar for: `"spintronic compute-in-memory macro for secure AI edge devices"`
- **Prospects for Analog Circuits in Deep Networks** (S.-C. Liu, J. P. Strachan, A. Basu). https://arxiv.org/abs/2106.12444. A review comparing charge-, time- and current-mode analog MAC circuits. Its main conclusion is that mixed-signal designs clearly beat digital ones only at around 1-bit MACs, which supports the binary MTJ / BNN direction.
- **Evaluation of STT-MRAM as a Scratchpad for Training in ML Accelerators** (S. Roy, C. Wang, A. Raghunathan). https://arxiv.org/abs/2308.02024. Digital memory, not a crossbar. Useful for its WER-vs-pulse model: the write error rate falls exponentially with current, from about 1e-9 nominal to about 8e-4 with relaxed writes. Errors in sign and exponent bits stop training from converging; errors in mantissa bits barely matter.

---

## Comparison table (batch 2)

| # | Paper (year) | Focus | TMR / contrast | R_P | Array | ADC / readout | Write errors? | Hardware? | NN / dataset | Key number |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Roy, Patil, Shanbhag (2022) | SNR limits | contrast ~2 (MRAM) | 3 kΩ | N = 512 | ≥6-bit ADC needed | No | No (model + SPICE) | ResNet-20 / CIFAR-10 | MRAM SNR peaks at ~500 rows |
| 2 | Jacob et al. (2023) | VC-MRAM + in-cell converter | n/a (digitized per row) | not given | 256 rows active | switched-cap MAC | No | No (28 nm layout) | not given | <1 LSB at 256 rows |
| 3 | Mugdho et al. (2026) | Spintronic logic-in-memory | 133% | 3.15 kΩ | 1024×64 | partial sense amps + CMOS adder | Yes (2e-6) | No | LeNet-5, ResNet-20 | raw 25.5% → fixed 98.3% (MNIST) |
| 4 | Rasch et al. (2023) | HW-aware training | PCM-calibrated | n/a | 512×512 | 8-bit | n/a | No | 11 models | gap 11.3% → 1.1% |
| 5 | Feng et al. (2025) | Noise-aware STE training | generic lognormal | n/a | n/a | int8 | n/a | No | VGG/ResNet / CIFAR-10 | up to +5.3% |
| 6 | Dillavou et al. (2023/24) | Discrete analog learning | n/a | n/a | 32 edges | custom I/O | n/a | **Yes (discrete MOSFETs)** | XOR, regression | trains in ~10 s |

---

## Updates to the candidate gaps from Map #1

- **Gap A (MTJ-faithful PCB emulator).** Stronger now. Papers 1 and 3 give concrete numbers to build to: R_P of about 3–6 kΩ and contrast of about 2–2.3. Paper 6 shows discrete-part analog ML hardware can be published.
- **Gap B (low TMR and stochastic writes together).** Paper 3 handles write errors, but in digital logic, not in an analog MAC, so the joint analog case is still open.
- **Gap C (map of TMR, rows active and ADC bits).** Paper 1 gives an **analytical prediction** for MRAM: a 6-bit minimum ADC and an SNR peak at about 500 rows. Nobody has checked it with physical readout hardware. "Validating an analytical SNR model on a discrete emulator" is a clean, testable angle.
- **Gap D (training calibrated on hardware).** Stronger now. Rasch et al. explicitly list hardware verification, chip-in-the-loop compensation and other memory types as future work.
- **New candidate, gap E: biased (non-zero-mean) MTJ errors versus noise-aware training.** Feng et al. admit their method breaks under non-zero-mean noise. MTJ write errors can be asymmetric between the two switching directions. Open question: does noise-aware training still work when the injected errors are biased the way real MTJs are? Most of this is software work, cheap to test in Colab, and a board could add measured readout noise later.

---

## Search strings for batch 3 (not yet run)

- Scholar: `"write error rate" asymmetric "parallel to antiparallel" STT-MRAM`
- Scholar: `"analog front-end" crossbar "transimpedance amplifier" noise "in-memory computing" measurement`
- arXiv: `all:"binary neural network" AND all:MRAM AND all:"in-memory" AND all:"ADC"`
- Scholar: `"ESP32" OR "microcontroller" "in-memory computing" emulator analog`
