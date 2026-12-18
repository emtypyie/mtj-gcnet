# MTJ Crossbar Literature Map #6: Error Models, Mux Parasitics, Temperature, and an Aerospace Angle

*Compiled 11 Dec 2026. I opened every link while compiling. Numbers come from the papers' text, so check them against the PDF before citing. Gap letters A–E refer to Maps #1–#5.*

---

## Part A: Error models and their blind spots

### 1. Bit Error Robustness for Energy-Efficient DNN Accelerators (2021)

- **Authors:** D. Stutz, N. Chandramoorthy, M. Hein, B. Schiele
- **Link:** https://arxiv.org/abs/2006.13977 (MLSys 2021)
- **What they solved:**
  - Combines robust quantization, weight clipping and **random bit error training (RandBET)**, so 8-bit and 4-bit DNNs keep working at bit error rates up to about 1–2.5%.
  - This lets SRAM run at lower voltage, saving roughly 20–30% energy.
- **What they ignored or simplified:**
  - **Bit flips are assumed equally likely in both directions (0→1 and 1→0).**
  - They also checked bit-error maps profiled from two real SRAM chips. One chip had column-aligned errors biased towards 0→1.
  - Fixed-point arithmetic itself is not emulated. The memory is SRAM, not MTJ.
- **Authors' own limitations and future work (clues):**
  - Modelling asymmetric or spatially biased errors would need chip-specific characterization, which **risks overfitting**.
  - BatchNorm is less robust, so they use GroupNorm instead.
  - Whether 2-bit networks can reach the same robustness is left open.
- **Parameters:**
  - Bit error rates tested: up to 2.5% (CIFAR-10), 0.001–1% (CIFAR-100), up to 20% (MNIST)
  - SimpleNet on CIFAR-10: 4.32% clean error at 8 bits
  - Wide ResNet on CIFAR-100: 18.53% error
- **Why it matters to you:** This is the standard "train with random bit errors" method, and it says outright that it assumes symmetric flips. It is the natural baseline for **gap E**: does RandBET still hold up under the roughly 30× asymmetric, log-normal MTJ error model from Maps #4 and #5?

### 2. A Survey on STT-MRAM Testing: Failure Mechanisms, Fault Models, and Tests (2020)

- **Authors:** L. Wu, M. Taouil, S. Rao, E. J. Marinissen, S. Hamdioui (TU Delft, imec)
- **Link:** https://arxiv.org/abs/2001.05463
- **What they solved:**
  - Maps STT-MRAM manufacturing defects to fault models and tests. Defects include MgO pinholes, barrier-thickness variation, interface roughness, sidewall redeposition, and open contacts or vias.
- **What they ignored or simplified:**
  - No defect occurrence rates; the authors say these haven't been studied enough.
  - No neural-network impact.
- **Authors' own limitations and future work (clues):**
  - They call for defect rates, physics-based defect models validated by measurement, and mitigation at device, circuit and system level.
  - Peripheral-circuit faults are largely unexplored.
- **Parameters:**
  - Commercial products need **TMR ≥ 150%**.
  - **R_AP falls with temperature while R_P barely changes, so TMR drops.**
  - Barrier thickness ranges 0.86–1.07 nm around a 1 nm nominal.
  - **Silicon data show that linear resistors model MgO pinholes poorly.**
- **Why it matters to you:** This is a caveat for your emulator. A plain resistor is a fair stand-in for a *healthy* P or AP cell. It is **not** a faithful stand-in for a pinhole defect, which is nonlinear. A paper should say this openly. You could model shorts as a resistor plus a diode, or limit your claims to hard shorts.

---

## Part B: Your board's own parasitics

### 3. A Multiplexable Op-Amp Interface for Accurate Readout of Remote Resistive Sensors (2026)

- **Authors:** S. Kuankid, J. Jittakort, A. Aurasopon
- **Link:** https://doi.org/10.3390/s26020461 (MDPI, open access, published 10 Jan 2026; journal not named on the page but the DOI prefix suggests *Sensors*; PMC copy: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12846225/)
- **What they solved:**
  - A single-op-amp, two-phase excitation readout that **cancels the multiplexer's on-resistance and the wire resistance**.
  - Uses a CD4051B mux, an OP07 op-amp and the Arduino Mega's 10-bit ADC, averaging 100 samples per phase. Maximum error is 0.23%.
- **What they ignored or simplified:**
  - One sensor read at a time, not summed currents (no MAC).
  - The reference resistor has 10% tolerance. The ADC uses the supply as its reference.
- **Authors' own limitations and future work (clues):**
  - The CD4051B on-resistance is nonlinear near the supply rails.
  - Future work: full matrix with multiple column returns, higher-resolution ADC, precision voltage reference, lower-on-resistance switches.
- **Parameters:**
  - **CD4051B on-resistance about 125 Ω near 2.5 V and above 300 Ω near 0 V or 5 V**
  - Test range **0.5–3.5 kΩ**, which is right in the MTJ R_P range
  - Error stays within 0.23% with 20–100 Ω of lead resistance
- **Why it matters to you (my own arithmetic):**
  - With R_P = 6 kΩ, a 125–300 Ω mux in series adds **2–5% error**, and that error depends on the signal voltage, so it is nonlinear.
  - It also compresses TMR. (15 k + 0.3 k) / (6 k + 0.3 k) gives an effective 143% instead of 150%.
  - So mux on-resistance is a **first-order effect** for an MTJ emulator, not a detail. You can either cancel it (this paper's method), choose lower-on-resistance switches, or **turn it into a feature**: it behaves like the line and access resistance that Chen 2023 (Map #5) says limits real MTJ arrays.

---

## Part C: Temperature, which matters for aerospace

### 4. A Read Margin Enhancement Circuit with Dynamic Bias Optimization for MRAM

- **Authors:** R. Chen, A. Lee, Y. Hu, X. Kou
- **Link:** https://arxiv.org/abs/2309.09797 (an IEEE brief; the page doesn't name the venue or year)
- **What they solved:**
  - A feedback circuit tracks the read voltage that gives the best sensing margin as temperature and process shift.
  - BER drops by 1–2 orders of magnitude (8.71e-5 versus 1.3e-3 to 3.5e-3 with fixed references), at about 5% extra power and 6% extra area.
- **What they ignored or simplified:**
  - Post-layout simulation only (28 nm, Verilog-A MTJ model). Sense-amp offset is not quantified.
  - Memory read only, not compute-in-memory.
- **Authors' own limitations and future work (clues):**
  - Tracking degrades at extreme temperatures. Better search algorithms could help.
- **Parameters:**
  - **TMR 100% at room temperature but 70% at 125 °C**; R_P 10 kΩ
  - V_h 0.3 V, dropping to 0.22 V
  - Optimal read voltage falls about 50% from room temperature to 400 K
  - Process variation σ/μ of 5%
- **Why it matters to you:** Temperature lowers TMR in a predictable way, so **a temperature sweep can be emulated as a TMR sweep**: swap or switch the R_AP resistors. That ties gap C to an aerospace operating range (−40 to +125 °C) without needing a thermal chamber.

### 5. Guidance and Control Neural Network Acceleration using Memristors (2024/25)

- **Authors:** Z. A. Rudge, D. Izzo, M. Fieback, A. Gebregiorgis, S. Hamdioui, D. Dold (TU Delft, **ESA Advanced Concepts Team**)
- **Link:** https://arxiv.org/abs/2509.02369
- **What they solved:**
  - The first study of a memristor in-memory accelerator running a spacecraft **guidance and control network (G&CNET)**: an MLP with three hidden layers of 128 units, outputting low-thrust control.
  - Uses PCM and RRAM noise models in IBM's AIHWKit.
- **What they ignored or simplified:**
  - **Simulation only. Radiation and temperature are not modelled.** MTJs are not covered.
  - The best analog model is still about 10× worse than digital.
- **Authors' own limitations and future work (clues):**
  - They admit simulation cannot fully capture reality.
  - Future work: low-pass filtering of outputs, ensembles, temporal redundancy, energy comparison against MCUs and GPUs, and **building and characterizing real hardware**.
- **Parameters:**
  - 7-bit DACs, 9-bit ADCs; 8 bit-slices per weight
  - Read noise about 2% (PCM) and 1% (RRAM)
  - Stuck-at faults swept from 1% to 80%. At 10% faults the loss is about 0.34 without retraining and about 0.086 with it.

### 6. Memristor-Based Neural Network Accelerators for Space Applications: Enhancing Performance with Temporal Averaging and SIRENs (2025)

- **Authors:** Z. A. Rudge, D. Dold, M. Fieback, D. Izzo, S. Hamdioui (TU Delft, ESA, U. Vienna)
- **Link:** https://arxiv.org/abs/2509.04506
- **What they solved:**
  - Bit-slicing and **layer-by-layer temporal averaging** close most of the gap to digital. G&CNET loss falls from about 0.07 to 0.01, and asteroid-geodesy network loss from 0.3 to 0.007.
- **What they ignored or simplified:**
  - Simulation only. RRAM and PCM only; MRAM is mentioned only in passing.
- **Authors' own limitations and future work (clues):**
  - The G&CNET is sensitive to drift and faults.
  - **Hardware validation is future work.**
- **Why papers 5 and 6 matter to you:** You study CSE and Aerospace. An ESA-affiliated group has said in two papers that **analog-IMC guidance networks need real-hardware validation** and **left MTJs out**. "An MTJ-faithful hardware-in-the-loop emulator running a G&CNET-style controller across a temperature-driven TMR range" combines gaps A and C with a domain hook few hardware papers have. Their networks are small MLPs, which fits a small board.

---

## Supporting read

- **A Distributed Emulation Environment for In-Memory Computing Systems** (Bougioukou, Petropoulos, Toulgaridis, Chatzimichail, Antonakopoulos, 2025). https://arxiv.org/abs/2510.08257. The DOI 10.1109/I2MTC62753.2025.11078997 points to **IEEE I2MTC 2025**; that's my inference from the DOI, not stated on the page. The same Patras group made the FPGA PCM emulator in Map #1. Only the abstract was readable, which describes a scalable emulator for prototyping IMC chips with no crossbar details. It shows that measurement-focused venues like I2MTC take emulator papers.

---

## Comparison table (batch 6)

| # | Paper (year) | Topic | Device | Key params | Real hardware? | NN? | Key point for you |
|---|---|---|---|---|---|---|---|
| 1 | Stutz et al. (2021) | Random bit-error training | SRAM | BER up to 2.5% | profiled chip maps | CIFAR-10/100, MNIST | Assumes symmetric flips, a baseline for gap E |
| 2 | Wu et al. (2020) | STT-MRAM defect/fault survey | STT-MRAM | TMR ≥ 150%; R_AP falls with temperature | mixed | No | Resistors model pinholes poorly |
| 3 | Kuankid et al. (2026) | Mux-Ron-cancelling readout | resistors | CD4051B 125–300 Ω; 0.5–3.5 kΩ | **Yes (Arduino board)** | No | Mux Ron is a first-order MTJ-emulator error |
| 4 | Chen et al. | Temperature-tracking MRAM read | MRAM | TMR 100% → 70% at 125 °C; R_P 10 kΩ | No | No | Temperature sweep = TMR sweep |
| 5 | Rudge et al. (2024/25) | Space G&C on memristor IMC | PCM, RRAM | 7-bit DAC, 9-bit ADC | No | G&CNET MLP | ESA asks for real hardware; no MTJ |
| 6 | Rudge et al. (2025) | Temporal averaging for space NNs | RRAM, PCM | bit-slicing + averaging | No | G&CNET, geodesyNet | Hardware validation is future work |

---

## Venues where the verified papers in Maps #1–6 appeared

*This is a factual list from the papers above, not a recommendation on acceptance odds.*

| Type | Venue (example paper) |
|---|---|
| IEEE circuits conferences | ISCAS (Roy 2022; Petropoulos 2020), ICECS (Chen 2023), ESSCIRC (Roy 2023), GLSVLSI (CRAM-ER 2026) |
| IEEE measurement conference | I2MTC (Bougioukou 2025, inferred from DOI) |
| ML systems | MLSys (Stutz 2021) |
| Open-access journals | MDPI *JLPEA* (Ng 2026), *Electronics* (Alyaev 2025), *Sensors* (Kuankid 2026), *Micromachines* (An 2022); IOP *Neuromorphic Computing and Engineering* (Bengel 2022); IEEE *JxCDC* (Jacob 2023); *Ceylon J. Sci.* (Naim 2026) |

---

## Updates to the gaps

- **Gap E.** RandBET (paper 1) is the obvious baseline. Its authors say symmetric flips are an assumption and that asymmetric modelling is untested. That makes the Colab-only first step more precise: compare RandBET trained on symmetric flips against MTJ-realistic asymmetric, log-normal flips.
- **Gap A.** Two honesty points for the method section. Resistors are fine for healthy cells but poor for pinhole defects (paper 2). Mux on-resistance is a 2–5% nonlinear error that you must cancel, characterize, or deliberately use (paper 3).
- **Gap C.** Temperature can be emulated as TMR (paper 4: 100% → 70% at 125 °C), which gives an aerospace operating-range sweep at no extra cost.
- **Possible new framing, gap F: an aerospace application.** The ESA/TU Delft papers (5, 6) run space guidance networks on simulated analog IMC, leave out MTJs, and call for hardware validation. An MTJ-faithful board running a small G&CNET-style MLP over a temperature-driven TMR range would connect your two degrees. This is not a separate gap so much as a strong application wrapper for A + C.

### Gap status after 6 batches

| Gap | Evidence | Cheapest first step |
|---|---|---|
| A: MTJ-faithful PCB emulator | Strong | 8-cell single column: TIA, calibrated ESP32-S3 ADC, mux-Ron characterization |
| B: Low TMR + stochastic writes together | Medium | Firmware P/AP choice on the same board |
| C: Map of TMR, rows active and ADC bits (+ temperature) | Strong | Swap R_AP to sweep TMR 70–150%; rows 1–16 |
| D: Fixes calibrated on hardware | Medium | BN re-tuning using board-measured errors |
| E: Biased MTJ errors vs noise-aware training | Strong | Colab: RandBET with symmetric vs asymmetric log-normal flips |
| F: Aerospace application wrapper | New | Reproduce a small G&CNET MLP in software first |

---

## Search strings for batch 7 (not yet run)

- Scholar: `"guidance and control" neural network "in-memory computing" OR "analog accelerator" spacecraft`
- Scholar: `MRAM "total ionizing dose" OR "single event" MTJ radiation tolerance`
- arXiv: `all:("RandBET" OR "random bit error training") AND all:asymmetric`
- Scholar: `MTJ pinhole "nonlinear" I-V model defect resistance`
