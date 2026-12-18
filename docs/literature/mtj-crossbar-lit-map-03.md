# MTJ Crossbar Literature Map #3: Asymmetric Writes, Readout Offsets and Noise, Cheap Fixes

*Compiled 11 Dec 2026. Every link below was opened and read. Numbers come from the papers' text, so check them against the PDF before you cite them. Gap letters A–E refer to Maps #1 and #2.*

---

## Part A: Are MTJ write errors lopsided? (evidence for gap E)

### 1. Write Asymmetry of Spin-Orbit Torque Memory Induced by In-Plane Magnetic Fields (2021)

- **Authors:** B. Jiang, D. Wu, Q. Zhao, K. Lou, Y. Zhao, Y. Zhou, C. Tian, C. Bi
- **Link:** https://arxiv.org/abs/2110.12116
- **What they solved:**
  - Shows that SOT-MRAM write currents are **intrinsically asymmetric**: switching one way needs a different current from switching the other way.
  - The asymmetry can be tuned, and nearly cancelled, with the in-plane field. They explain it by domain-expansion switching in one direction and occasional random coherent switching.
  - The introduction notes that STT-MRAM also has direction-dependent critical current and switching time.
- **What they ignored or simplified:**
  - Micron-scale Hall bars with no reference layer, so not a full MTJ.
  - One material stack. Write error rates are not measured.
- **Authors' own limitations and future work (clues):**
  - Below a tilt angle of about 0.24°, switching is only partial.
  - The random coherent switching adds extra asymmetry that is hard to control.
  - Future work: check the effect in nanoscale devices and field-free SOT designs.
- **Parameters:**
  - At 300 Oe: Ic = −0.31 mA in one direction versus 0.14 mA in the other (**about 2× asymmetry**)
  - |ΔIc|/|Ic| goes above 1000% when |H| > 400 Oe. The asymmetry vanishes near ±200 Oe.
  - 1 ms pulses; Hk about 2.2 kOe
- **Why it matters to you:** If a single write pulse drives both directions, one direction fails more often. That gives a **biased (non-zero-mean) weight error**, which is exactly the case Feng et al. (Map #2) admit their training method can't handle.

### 2. EXTENT: Enabling Approximation-Oriented Energy Efficient STT-RAM Write Circuit (2022)

- **Authors:** S. Seyedfaraji, J. Talafy, M. M. Sabry, S. Rehman
- **Link:** https://arxiv.org/abs/2208.07838 (no venue printed on the page)
- **What they solved:**
  - A write driver with four approximation levels. It saves about 33% write energy by relaxing writes for low-priority data and cuts the current as soon as the cell flips.
- **What they ignored or simplified:**
  - HSPICE with 32 nm PTM models, gem5 and MiBench. **No NN accuracy.** Application quality is inferred from WER.
- **Authors' own limitations and future work (clues):**
  - Future work: smart software partitioning of data by priority.
- **Parameters:**
  - States that **P→AP write failures are much rarer than AP→P failures**, and that writing a "1" costs about 2.5× the time and energy of writing a "0". **No per-direction WER numbers are given.**
  - Table values: R_P 4.2 kΩ; R_AP 6.6 kΩ; TMR "200%"; Ic 200 µA; 10 ns pulse
  - Caution: these values don't agree with each other. 4.2 kΩ and 6.6 kΩ give about 57% TMR, not 200%. Don't cite them without checking.
- **Why it matters to you:** It confirms that the asymmetry is known at circuit level. It is still not quantified per direction, and not studied for NN accuracy.

---

## Part B: What the readout chain really adds (offset, noise, ADC)

### 3. Experimental Body-Input Three-Stage DC Offset Calibration Scheme for Memristive Crossbar (2021)

- **Authors:** C. Mohan, L. A. Camuñas-Mesa, E. Vianello, C. Reita, J. M. de la Rosa, T. Serrano-Gotarredona, B. Linares-Barranco
- **Link:** https://arxiv.org/abs/2103.02651
- **What they solved:**
  - Op-amp **DC offset** in each crossbar row is a real accuracy limit when read voltages are small.
  - A three-stage calibration (coarse, fine, finer) trims it to under 0.1 mV. **Measured on real hardware:** a 130 nm chip with OxRAM, on a test PCB driven by a Spartan-6 FPGA.
- **What they ignored or simplified:**
  - A 4×4 array, with only row 1 calibrated and shown.
  - Calibration is done by hand from a button board. **No MAC or NN accuracy.**
- **Authors' own limitations and future work (clues):**
  - Results are limited by mismatch, electrical noise and OxRAM effects.
  - Lower offsets would allow lower read-pulse amplitudes and better scalability.
- **Parameters:**
  - LRS 13.7 kΩ; HRS 845.9 kΩ; read 0.3–0.33 V (50 mV pulse for the power figure)
  - Measurement noise σ about 200 µV (averaged over 10^8 samples); about 0.8 µW for the 4×4 array
- **Why it matters to you:** It is a test setup close to yours (PCB, FPGA or MCU, discrete support parts). With MTJs the signal difference is small (contrast about 2), so **op-amp offset could matter more than with ReRAM, whose contrast is about 60 here**. That makes offset calibration a natural part of gap A or C.

### 4. Impact of Device and Circuit Errors on VMM in VCM ReRAM Crossbars (2022)

- **Authors:** C. Bengel et al. (the page lists only the first author; check the full list on the article page)
- **Link:** https://doi.org/10.1088/2634-4386/ac6d04 (*Neuromorphic Computing and Engineering* 2:034001, open access)
- **Exact title:** It wasn't shown in my fetch, so the heading above is my description. To find the paper, search Google Scholar for: `Bengel 2022 "Neuromorphic Computing and Engineering" VCM ReRAM vector-matrix multiplication read disturb`
- **What they solved:**
  - Breaks VMM error down into programming variability, read disturb, read noise (RTN) and ADC counting error, using **measured** devices plus a JART compact model.
  - **LRS variability dominates when many cells are read in parallel.**
  - Reading in the RESET direction drifts more slowly.
- **What they ignored or simplified:**
  - Binary weights and inputs only, a 32×1 line array, large devices. **No NN.**
- **Authors' own limitations and future work (clues):**
  - Larger arrays, where series resistance and parasitic capacitance matter.
  - Multiple drivers.
  - New ways to mitigate errors, because self-timed readout doesn't track read noise.
- **Parameters:**
  - LRS about 3 kΩ; HRS about 30 kΩ (1T1R simulation: 1.6 kΩ and 300 kΩ)
  - Ring-oscillator ADC, 5.1 ns evaluation window
  - 8-bit words; 256 input patterns
- **Why it matters to you:** "Low-resistance state variability dominates" matters for MTJs. Both MTJ states are low-resistance (a few kΩ), so both states' variation counts. A board could test this directly with resistor tolerance (1% vs 5%) as the stand-in for variability.

---

## Part C: Cheap mitigation

### 5. Examining the Role and Limits of Batchnorm Optimization to Mitigate Diverse Hardware-Noise in In-Memory Computing (2023)

- **Authors:** A. Bhattacharjee, A. Moitra, Y. Kim, Y. Venkatesha, P. Panda (Yale)
- **Link:** https://arxiv.org/abs/2305.18416
- **What they solved:**
  - The weights stay frozen and only the BatchNorm γ and β are re-tuned under noise. That recovers much of the accuracy lost to read noise, drift and **wire parasitics**, with no re-programming.
- **What they ignored or simplified:**
  - Simulation only. **ADC non-idealities and write noise are not modelled.**
  - Only conv layers sit on crossbars; everything else is ideal digital.
  - Devices are FeFET, PCM and RRAM. **No MTJ.**
- **Authors' own limitations and future work (clues):**
  - BN adaptation stops working once the distribution shift is too large and non-linear, at high noise or long drift.
- **Parameters:**
  - 64×64 crossbar (128×128 for parasitics); 8-bit weights from 4-bit devices; 8-bit inputs
  - Parasitics: R_driver 1 kΩ, R_wire_row 5 Ω, R_wire_col 10 Ω, R_sense 1 kΩ
  - VGG16 on CIFAR-10 (88.62% baseline): **128×128 RRAM with parasitics drops to 32.9%, and BN tuning brings it back to 87.81%**
  - Read noise σ = 0.15: 77.89% even with BN tuning
- **Why it matters to you:** BN re-tuning costs almost nothing and runs on a laptop. Open question: **does it fix errors measured on a real board, including ADC error and binary MTJ-like weights, which the paper didn't test?** This fits gap D.

### 6. Variability-Aware Memristive Crossbars: A Tutorial (2022), used as a checklist

- **Authors:** A. P. James, L. O. Chua
- **Link:** https://arxiv.org/abs/2204.09543
- **What it gives you:** A taxonomy of everything that goes wrong in a crossbar:
  - Device-to-device variation and programming nonlinearity
  - Peripherals: wire R and RC, static and dynamic IR drop, sense-amp offset and delay, ADC/DAC offset, gain and nonlinearity, partial-sum quantization, PVT
  - Sneak paths
- **What's missing:** Almost no numbers, no NN results and no new measurements.
- **Authors' own open problems (clues):**
  - No universal compensation for device-to-device variability.
  - **Peripheral compensation is "an open problem".**
  - Generic imperfect-device models are still missing.
- **Why it matters to you:** Use it as the list of effects to decide which ones your emulator reproduces and which it leaves out. Reviewers will ask about that.

---

## Comparison table (batch 3)

| # | Paper (year) | Topic | Device | R values | Array | Readout | Real hardware? | NN? | Key number |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Jiang et al. (2021) | Write asymmetry | SOT (Hall bar) | n/a | single device | Hall sensing | **Yes (devices)** | No | ~2× Ic asymmetry at 300 Oe |
| 2 | Seyedfaraji et al. (2022) | Approximate STT writes | STT-MRAM | 4.2 / 6.6 kΩ (inconsistent) | n/a | n/a | No (HSPICE) | No | AP→P fails more; 2.5× write cost |
| 3 | Mohan et al. (2021) | Op-amp offset calibration | OxRAM | 13.7 kΩ / 846 kΩ | 4×4 | on-chip op-amps + PCB ADC | **Yes (chip + PCB)** | No | offset <0.1 mV; noise ~200 µV |
| 4 | Bengel et al. (2022) | VMM error budget | VCM ReRAM | ~3 / 30 kΩ | 32×1 | ring-osc ADC | **Yes (devices)** | No | LRS variability dominates |
| 5 | Bhattacharjee et al. (2023) | BN-only recovery | FeFET/PCM/RRAM | n/a | 64×64, 128×128 | not modelled | No | VGG16, ResNet-18 | 32.9% → 87.8% with BN tuning |
| 6 | James & Chua (2022) | Tutorial / taxonomy | memristors | n/a | n/a | n/a | No | No | checklist of effects |

---

## Updates to the candidate gaps

- **Gap E (biased MTJ errors versus noise-aware training).** Stronger. Papers 1 and 2 confirm the switching asymmetry, about 2× in critical current. **Still missing:** clean per-direction WER numbers for STT devices, which the next batch should look for. Experiment idea (software only): inject asymmetric P↔AP flip rates and compare ordinary training, noise-aware training and BN re-tuning.
- **Gap A and C (emulator and boundary map).** Papers 3 and 4 add two effects a discrete board can reproduce and SPICE studies usually skip: **op-amp DC offset** and **low-state variability**. With an MTJ contrast of only about 2, offset could matter more than it does for ReRAM. That is a measurable, testable claim.
- **Gap D (fixes calibrated on hardware).** Paper 5 gives the cheapest fix to test (BN re-tuning). It was never checked against measured readout errors or binary MTJ weights.
- **Overall pattern across all 3 batches:** Hardware papers (Mohan, Bengel, Alyaev, Ng) measure circuits but run **no NN**. NN papers (Bhattacharjee, Rasch, Feng, STRIDe) run networks but are **simulation only**. Linking the two on cheap hardware is the common thread behind gaps A–E.

---

## Search strings for batch 4 (not yet run)

- Scholar: `"write error rate" "AP to P" "P to AP" STT-MRAM measured pulse width`
- Scholar: `"op-amp offset" OR "TIA offset" "in-memory computing" accuracy MRAM`
- arXiv: `all:MRAM AND all:"batch normalization" AND all:(noise OR variation)`
- Scholar: `"resistor tolerance" OR "discrete resistors" crossbar emulation neural network`
