# MTJ Crossbar Non-Idealities and Discrete Crossbar Emulation: Literature Map #1

*Compiled 11 Dec 2026. Every link below was opened and read during compilation. Numbers come from the papers' text. Check them against the PDF before you cite them in a paper.*

---

## Workflow (confirmed)

- **Phase:** Exploration only. No problem statement is locked in yet.
- **Each batch gives:** real open-access papers (2019–2026) with links, what each paper solved, what it simplified, the authors' own limitations and future work, and the concrete hardware numbers.
- **Output:** Markdown you can paste into Google Docs (*Edit → Paste from Markdown*). Where a link can't be verified, I give a Google Scholar or arXiv search string instead.

---

## Part A: MTJ / MRAM crossbar non-idealities

### 1. Implementing Binarized Neural Networks with Magnetoresistive RAM without Error Correction (2019)

- **Authors:** T. Hirtzlin, B. Penkovsky, J.-O. Klein, N. Locatelli, A. F. Vincent, M. Bocquet, J.-M. Portal, D. Querlioz
- **Link:** https://arxiv.org/abs/1908.04085 (PDF: https://arxiv.org/pdf/1908.04085)
- **What they solved:**
  - Binarized NNs (BNNs) tolerate stochastic MRAM write errors without ECC. Accuracy barely moves up to a bit error rate (BER) of 1e-3.
  - Accepting a higher BER lets you program with weaker or shorter pulses, which cuts programming energy by about 2x.
- **What they ignored or simplified:**
  - Errors are injected into the weights in software (inference only). There is no analog MAC; the readout is digital.
  - No sense amplifier, ADC, or read path is modelled. Only the write circuit is simulated (Spectre, 28 nm, Verilog-A MTJ).
  - Absolute R_P and R_AP are not given. No array size or parasitics.
- **Authors' own limitations and future work (clues):**
  - The switching model (Sun's model) is a "reasonable approximation" that holds only well above the critical voltage Vc.
  - Accuracy drops sharply above BER 1e-2.
  - Training with the known BER in the loop should help further.
- **Parameters:**
  - TMR 150%; RA 4 Ω·µm²; MTJ diameter 32 nm; Vc 190 mV; write voltage 2·Vc
  - Variability 5% (relative σ on TMR and R_P); switching time gamma-distributed (relative σ about 0.25)
  - Commercial target BER 1e-6
  - Accuracy at BER 1e-2: MNIST FC 98.3% → 98.1%; CIFAR-10 CNN 87.65% → 86.9%; ImageNet binarized AlexNet top-5 69.7% → 67.9%

### 2. Proposal of Analog In-Memory Computing with Magnified TMR Ratio and Universal STT-MRAM Cell (2021)

- **Authors:** H. Cai, Y. Guo, B. Liu, M. Zhou, J. Chen, X. Liu, J. Yang (Southeast University)
- **Link:** https://arxiv.org/abs/2110.03937
- **What they solved:**
  - Low TMR is the core problem for analog MTJ MAC. This paper adds a pass transistor and a latch at the periphery that turn about 200% TMR into a much larger effective "magnified TMR" (m-TMR). The bit-cell itself is unchanged.
  - A current mirror with feedback improves linearity, and a 4-bit SAR ADC reads the output. Efficiency is 9.47–25.4 TOPS/W.
- **What they ignored or simplified:**
  - Simulation only: Spectre, 28 nm PDK, typical-typical corner at 27 °C.
  - No wire parasitics, ADC noise, or temperature effects. Monte Carlo covers only the latch yield.
  - **No neural network accuracy at all.** The only test is a 2-bit input × 1-bit weight, 4-term MAC (max INL 1.25 LSB).
- **Authors' own limitations and future work (clues):**
  - Because of low TMR, STT-MRAM IMC is only slightly more energy-efficient than other NVMs.
  - Latching takes at least one third of the analog power.
  - They point to IoT edge AI as the target use.
- **Parameters:**
  - R_P 6 kΩ; R_ref 9.5 kΩ; TMR 200% nominal, swept 50–250%. This implies R_AP of about 18 kΩ (my calculation, not stated in the paper).
  - 4-bit SAR ADC; 0.9 V supply; up to 64 rows active
  - Caution: the paper reports m-TMR as about 7,500× in one place and about 15,000 in another.

### 3. A Noise-Tolerant, Resource-Saving Probabilistic Binary Neural Network Implemented by the SOT-MRAM Compute-in-Memory System (2024)

- **Authors:** Y. Gu, P. Huang, T. Chen, C. Fu, A. Chen, S. Peng, X. Zhang, X. Kou
- **Link:** https://arxiv.org/abs/2403.19374
- **What they solved:**
  - Treats stochastic switching as a feature. A measured SOT device gives random binary weights with a tunable probability, which builds a probabilistic BNN.
  - Comparators replace ADCs, and an MCU averages the comparator outputs over many sampling cycles.
- **What they ignored or simplified:**
  - Only one device was measured. The array is a circuit simulation (40 nm PDK) of the first layer only. Later layers run in Matlab/PyTorch.
  - Circuit noise and device-to-device variation are merged into a single "weight variation" number.
  - The MAC output is assumed Gaussian (central limit theorem). No energy numbers are given.
- **Authors' own limitations and future work (clues):**
  - Output noise can propagate and add up through layers.
  - More sampling cycles raise accuracy but cost time and power. They chose 10 cycles as the tradeoff.
- **Parameters:**
  - TMR 156% (zero bias); MTJ 300 × 600 nm; RA 1.51e-9 Ω·m²
  - Switching probability 21.6% at 0.5 V with a 40 ms pulse; σ 1.67%
  - Array 32 × 9 (CONV-1)
  - MNIST: 97.78% with 7.01% weight variation after 10 cycles, against a 98.4% ideal

### 4. Evaluation of Wafer-Scale SOT-MRAM for Analog Crossbar Array Applications (2025)

- **Authors:** S. Liu, C.-Y. Hu, M.-Y. Song, X. Bao, J. A. C. Incorvia (UT Austin and TSMC)
- **Link:** https://arxiv.org/abs/2510.25853
- **What they solved:**
  - Measures real devices from 300 mm-compatible 4 Kb SOT-MRAM arrays and feeds the measured statistics into network-level simulation: 2-bit quantized inference, stochastic BNN training, and probabilistic graph models.
  - The most honest "real device to accuracy" numbers in this set.
- **What they ignored or simplified:**
  - Array accuracy comes from CrossSim simulation using measured lookup tables, not an array running the network in hardware.
  - Lookup tables use the device average. Parasitics and peripheral or ADC noise are not discussed.
  - The 600% TMR case is a projection.
- **Authors' own limitations and future work (clues):**
  - Two-state devices limit analog weight resolution.
  - The 3-terminal SOT cell costs more area than STT.
  - Raising TMR and lowering device-to-device variation are the main levers.
  - Asymmetric update bias voltages hurt training accuracy.
- **Parameters:**
  - TMR 150% (headline), 166% (average of 100 devices); device 75 × 230 nm
  - Switching about 2 ns at under 1 V; 350 fJ per write at 10 ns
  - Conductance spread 9.4% (HRS) and 10.2% (LRS); write noise about 0.107%
  - 2-bit LeNet-5 on MNIST: 98.2% (QAT ideal) but **88% ± 3.2% with measured variation**. Noise-injection training recovers up to about 6 points.
  - Binary MLP on Fashion-MNIST: about 83%, falling to 76% with device-to-device variation. Comparator readout, no ADC.

### 5. STRIDe: Cross-Coupled STT-MRAM Enabling Robust In-Memory Computing for DNN Accelerators (2026)

- **Authors:** I. Ahmed, S. K. Gupta (Purdue)
- **Link:** https://arxiv.org/abs/2604.04483
- **What they solved:**
  - New cross-coupled bitcells raise the high/low current ratio from about 5 (standard 1T-1MTJ) to about 4,000–8,000, so XNOR and AND MACs survive multi-row activation.
- **What they ignored or simplified:**
  - SPICE-level work with 45 nm predictive models. Wire parasitics come from per-unit-length estimates.
  - **Assumes TMR of 400–450%**, well above the 150–170% measured in papers 3 and 4.
  - Assumes weight-stationary operation (rare writes), so write errors are not studied.
- **Authors' own limitations and future work (clues):**
  - Write cost is 1.39–1.64× higher. Bitcells are about 2.7–3× larger, or about 13–16% at macro level.
  - No future-work section.
- **Parameters:**
  - 64×64 arrays; 3-bit flash ADC at 8 wordlines active, 4-bit at 16
  - Process variation: Vth σ 25 mV, oxide σ 1.5%, diameter σ 5%; 1000 Monte Carlo runs per state
  - **Key number:** standard 1T-1MTJ ResNet-18 BNN on CIFAR-10 falls from 88.05% (software) to 45.83% with 8 wordlines active and to **12.52%** with 16. The 4-bit DNN falls from 92.36% to 87.14% and then 54.68%. STRIDe holds about 85–92%.

---

## Part B: Discrete and hardware-in-the-loop crossbar emulation

### 6. A Low-Power Mixed-Signal Differential In-Memory Matrix–Vector Computing Circuit Architecture with RISC-V Control for Edge AI (2026)

- **Authors:** D. Ng, K. H. Lam, et al. (the full list was truncated on the page; check it on the article page)
- **Link:** https://doi.org/10.3390/jlpea16030022 (open access, J. Low Power Electron. Appl. 16(3):22)
- **Why it matters:** This is **the closest existing work to your PCB plus ESP32 idea.**
- **What they solved:**
  - A physical 4-layer PCB crossbar. Digital potentiometers act as conductances, with LM324 TIAs, an 8-channel DAC and ADC, and ESP32-P4 control.
  - A differential pair of 8 × 16 arrays (described as 32 × 16 dual-layer) runs one pointwise-conv layer of a MobileNetV3 person-detection pipeline.
- **What they ignored or simplified:**
  - Emulates a **generic, wide-range resistive weight** (digital pots, 100 kΩ, 257 taps). No MTJ behaviour: no binary R_P/R_AP states, no low-TMR window, no stochastic writes.
  - No quantitative end-task accuracy, only qualitative detection results.
  - No explicit noise figure.
- **Authors' own limitations and future work (clues):**
  - Off-chip DAC and ADC take about 739 µs against 76 µs of analog compute, so the board is slower than the MCU alone.
  - Power is slightly higher with the board. Only one layer type is mapped.
  - Error rises at extreme resistances and near saturation.
  - Future work: 128×128 arrays, switched-capacitor operation, **advanced noise calibration**, and silicon.
- **Parameters:**
  - MCP4452-104 digital pots (100 kΩ, 257 taps); 1 kΩ TIA feedback; LM324 op-amps
  - DAC AD5308; ADC MAX11614. Bit depth not stated in the text; the mapping uses 256 levels.
  - Measured MAPE about 0.74% sweeping the input and about 3.8% (worst under 9%) sweeping conductance. TIA error under 2%.

### Supporting reads (verified, but outside the core six)

- **Neurosynaptic Core Prototype for Memristor Crossbar Arrays Diagnostics** (Alyaev et al., *Electronics* 2025). https://doi.org/10.3390/electronics14244965 (open access). A PCB board with an STM32, MAX14661 and ADG706 muxes, a THS4631 TIA, an AD8421 instrumentation amp and an AD7323 ADC for up to 64×64 real memristor arrays. Error stays under 3%, mostly from about 20 Ω of trace and switch resistance. **No NN was run;** VMM inference is listed as future work. Useful as a parts list and a parasitics reference.
- **Accurate Emulation of Memristive Crossbar Arrays for In-Memory Computing** (Petropoulos et al., IBM and Patras, ISCAS 2020). https://arxiv.org/abs/2004.03073. An FPGA emulator of PCM drift and 1/f noise, validated against a 90 nm PCM chip on a 784-250-10 MNIST network. It is a digital emulation, so analog circuit noise and IR drop are not modelled.
- **Using the IBM Analog In-Memory Hardware Acceleration Kit (AIHWKit)** (Le Gallo et al., 2023/24). https://arxiv.org/abs/2307.09357. The standard software simulator (defaults: 8-bit-like ADC and DAC, 512×512 tiles, ResNet-32 on CIFAR-10). It is the obvious baseline to compare a hardware emulator against.
- **A crossbar array of magnetoresistive memory devices for in-memory computing** (Jung et al., Samsung, *Nature* 601, 2022). https://doi.org/10.1038/s41586-021-04196-6. **Open access not confirmed.** This is the landmark 64×64 MRAM crossbar. It uses resistance summation to work around low MTJ resistance and gets 93.23% on MNIST in hardware against 95.24% in software. To find a free copy, search Google Scholar for: `"A crossbar array of magnetoresistive memory devices for in-memory computing"` and click "All versions".

---

## Comparison table

| # | Paper (year) | Device | TMR | R_P / R_AP | Array | Readout / ADC | Stochastic writes modelled? | Real hardware? | NN / dataset | Key accuracy result |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Hirtzlin et al. (2019) | STT-MRAM | 150% | not given (RA 4 Ω·µm²) | not given | digital, none modelled | Yes, BER sweep | No (Spectre + software) | FC/MNIST, CNN/CIFAR-10, AlexNet/ImageNet | ~flat to BER 1e-3; CIFAR 87.65→86.9% at 1e-2 |
| 2 | Cai et al. (2021) | STT-MRAM | 200% (50–250 swept) | 6 kΩ / ~18 kΩ (derived) | up to 64 rows | 4-bit SAR | No | No (Spectre 28 nm) | none | INL 1.25 LSB; 9.5–25.4 TOPS/W |
| 3 | Gu et al. (2024) | SOT-MRAM | 156% | not given | 32×9 | comparators + MCU averaging | Yes, used as a feature | 1 device measured | CNN / MNIST | 97.78% vs 98.4% ideal |
| 4 | Liu et al. (2025) | SOT-MRAM (300 mm) | 150–170% meas. | not given | 4 Kb fab; sim arrays | comparator (BNN) | Yes, measured probability | Devices yes, array inference no | LeNet-5 / MNIST, MLP / F-MNIST | 98.2% → 88% with measured variation |
| 5 | Ahmed & Gupta (2026) | STT-MRAM | 400–450% assumed | not given | 64×64 | 3–4-bit flash | No | No (SPICE 45 nm) | ResNet-18 BNN and 4-bit / CIFAR-10 | 1T-1MTJ BNN 88% → 12.5% at 16 rows on |
| 6 | Ng et al. (2026) | Digital pots (generic) | n/a | 0–100 kΩ, 257 taps | 2× 8×16 differential | off-board DAC/ADC, LM324 TIAs | No | **Yes, PCB + ESP32-P4** | MobileNetV3 layer / people detection | MAPE 0.7–3.8%; no accuracy number |

---

## Observations that cut across the papers

- **The TMR assumption varies by about 3×.** Measured devices are at 150–170% (papers 3 and 4). Circuit proposals assume 200% (paper 2) or 400–450% (paper 5). The gap between assumed and measured TMR is not tested anywhere on real readout hardware.
- **Write stochasticity and low TMR are studied separately.** Papers 1 and 3 model write errors but use digital or comparator readout. Papers 2 and 5 model low TMR and analog readout but no write errors. Paper 4 comes closest, but its array is simulated.
- **No paper runs a network through real analog readout with MTJ-like states.** Paper 6 has real analog hardware but generic weights. Every MTJ paper is simulation or single-device measurement.
- **Rows activated per read and ADC bits strongly limit low-TMR MACs** (paper 5: 45.8% → 12.5% going from 8 to 16 rows).

---

## Candidate research gaps (not ranked, no hypothesis chosen)

### Gap A: MTJ-faithful hardware-in-the-loop crossbar on a PCB
- The only ESP32-class PCB crossbar (paper 6) emulates wide-range generic resistors. Nobody has built a discrete emulator constrained to the binary, narrow R_AP/R_P window of real MTJs (about 2.5× at 150% TMR) with real op-amp and ADC noise.
- Clue: paper 6's future work names "advanced noise calibration". Paper 4's array results are simulation only.
- Scale check: MTJ R_P in the kΩ range (paper 2 uses 6 kΩ) is a practical range for discrete resistors and muxes.

### Gap B: Joint effect of low TMR and stochastic writes, measured on a physical readout chain
- Papers 1 and 3 cover write errors; papers 2 and 5 cover TMR. Nobody maps accuracy across the TMR × BER plane together with real readout noise.
- On a board, stochastic writes could be injected by the MCU choosing P or AP states with a measured switching probability (papers 3 and 4 report real probabilities).

### Gap C: Boundary map of TMR, rows active and ADC bits at realistic TMR
- Paper 5 shows standard 1T-1MTJ collapsing as more rows are activated, but at an assumed 400–450% TMR in simulation. A measured map at 100–200% TMR (TMR × rows active × ADC bits → accuracy) would give designers practical operating limits.
- A physical emulator adds what SPICE leaves out: comparator and ADC offsets, op-amp input offset, and mux on-resistance (the Alyaev et al. board found about 20 Ω).

### Gap D: Does training noise calibrated on hardware transfer?
- Paper 4 recovers about 6 points with noise injection. Paper 1 suggests training with a known BER. Paper 3 lumps all noise into one number.
- Open question: if the noise model is fitted to measurements from a physical emulator (not a Gaussian guess), does hardware-aware training transfer better than AIHWKit-style generic noise?

---

## Search strings for the next batch (not yet verified)

- arXiv: `all:(MTJ OR MRAM) AND all:crossbar AND all:(non-ideal OR nonideality OR variation)`
- Scholar: `"STT-MRAM" "in-memory computing" "IR drop" OR "sneak path" neural network accuracy`
- Scholar: `"memristor emulator" crossbar "digital potentiometer" neural network`
- Scholar: `"hardware-in-the-loop" analog in-memory computing crossbar`
- Scholar: `"low TMR" OR "limited TMR" MRAM "compute-in-memory" ADC`
