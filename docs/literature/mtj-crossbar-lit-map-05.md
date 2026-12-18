# MTJ Crossbar Literature Map #5: Write-Error Mechanisms, Defects, Scaling Limits, and Your ESP32's ADC

*Compiled 11 Dec 2026. I opened every link while compiling. Numbers come from each paper's text or abstract, so check them against the PDF before you cite them. Gap letters A–E refer to Maps #1–#4.*

---

## Part A: Why write errors are lopsided (the mechanism behind gap E)

### 1. Back-hopping in Spin-Transfer-Torque Switching of Perpendicularly Magnetized Tunnel Junctions (2020)

- **Authors:** T. Devolder, O. Bultynck, P. Bouquin, V. D. Nguyen, S. Rao, D. Wan, B. Sorée, I. P. Radu, G. S. Kar, S. Couet (imec, KU Leuven et al.)
- **Link:** https://arxiv.org/abs/2006.05108
- **What they solved:**
  - Single-shot, time-resolved measurements show that **back-hopping** (BH) is two switches in a row, P→AP and then AP→P'. The second switch comes from the thin spin-polarizing layer flipping.
  - BH appeared **only at one polarity**, during the P→AP write. AP→P writes showed none in these samples.
- **What they ignored or simplified:**
  - Four stacks that share one fixed layer system.
  - Joule heating of 50–200 K complicates the interpretation.
  - The mechanism is a conjecture, not directly measured.
- **Authors' own limitations and future work (clues):**
  - The mirror case (AP→P back-hopping) was not observed. They suggest testing it with field assistance.
  - Proposed mitigations: stronger coupling between the spin-polarizing and reference layers, different spacers, and free-layer tuning.
- **Parameters:**
  - TMR about 80%; RA 7.8–19.9 Ω·µm²; devices 60–90 nm
  - BH at 0.56–0.89 V; switching times about 9–10 ns
  - **WER 1.5% at the highest voltage** (dual-MgO stack)
- **Why it matters to you:** Raising the write voltage can make errors **worse, not better**, and only in one direction. A simple "BER falls as voltage rises" model, like the one in Hirtzlin 2019 (Map #1), misses this. Gap E's error-injection model should allow a direction-specific error floor at high write voltage.

### 2. Intrinsic Back-Switching Phenomenon in SOT-MRAM Devices (2025)

- **Authors:** K. Ray, J. Vigier, P. Usé, S. Martin, N. Lefoulon, C. Bouard, M. Drouard, G. Gaudin (SPINTEC, Antaios)
- **Link:** https://arxiv.org/abs/2503.19840 (v3, Nov 2025)
- **What they solved:**
  - A write-error study of back-switching in SOT devices. **Too much current makes switching random again.** So there is a narrow current window, between too little and too much, that writes reliably.
  - Pulse shaping widens that window. Macrospin simulation reproduces the regions of the WER map.
- **What they ignored or simplified:**
  - Hall-cross pillars, not full MTJs, so TMR is not reported.
  - Measured WER bottoms out at 1e-2 because only 100 cycles were run per point.
  - The simulation misses the gradual dependence on H_Y seen in measurements.
- **Authors' own limitations and future work (clues):**
  - The macrospin model is only an approximation; micromagnetic models are more accurate but slow.
  - Negative-current back-switching was not seen, which they attribute to their setup.
  - Suggested remedies: stronger damping, tuning the free-layer/damping-like-torque ratio, and compact models.
- **Parameters:**
  - Pillar about 60 nm on a 100 nm W track; Δ ≈ 45; H_k ≈ 2600 Oe
  - Simulated at 500 Oe: 550 µA does not switch, 650 µA switches reliably, **750 µA is random again**
  - Shaped pulses give WER under 2e-6 in complete cells
- **Why it matters to you:** Together with Map #4's Ray et al., this shows that MTJ write error is **not monotonic** in drive strength. That is a realistic feature an emulator can include and that most NN robustness papers leave out.

---

## Part B: Dead cells and how far an array can scale

### 3. Synapse-Neuron-Aware Training Scheme of Defect-Tolerant Neural Networks with Defective Memristor Crossbars (2022)

- **Authors:** J. An, S. Oh, T. V. Nguyen, K.-S. Min (Kookmin University)
- **Link:** https://doi.org/10.3390/mi13020273 (*Micromachines*, open access; also on PMC: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8878212/)
- **What they solved:**
  - Splits columns into three groups: badly defective columns are switched off, moderately defective ones are trained with a per-cell defect map, and healthy ones are trained normally.
  - This uses less defect-map memory than full per-cell training and gives better accuracy than per-column training.
- **What they ignored or simplified:**
  - Only the single device was measured; network-level results are simulation.
  - Absolute accuracy values appear only in the figures. The CIFAR-10 gains are small (0.6–0.8%).
  - Memristor-specific (LRS 10 kΩ, HRS 1 MΩ, so an on/off ratio of 100), not MTJ.
- **Authors' own limitations and future work (clues):**
  - Aimed at online training and edge devices with little memory for defect maps.
- **Parameters:**
  - Stuck-at defect rates of 10% and 20% (citing about 10% stuck-at-LRS and 4% stuck-at-HRS in fabricated arrays)
  - 784-300-10 MNIST network with ternary weights; ResNet and VGG16 on CIFAR-10
- **Why it matters to you:** Defect rates for MTJs are very different from memristors: NIST measured 99.2% yield, which is under 1% defects (Map #4). A board can plant **real shorts** (for example a 470 Ω resistor in place of a cell) at chosen locations and measure the real effect on the column current. No training paper validates its defect model that way.

### 4. Scaling Limits of Memristor-Based Routers for Asynchronous Neuromorphic Systems (2023)

- **Authors:** J. Chen, S. Yang, H. Wu, G. Indiveri, M. Payvand
- **Link:** https://arxiv.org/abs/2307.08116 (CC BY 4.0; the page says it won Best Paper at ICECS 2023)
- **What they solved:**
  - Closed-form equations for how **line resistance and off-state leakage** shrink the effective on/off ratio as a crossbar grows. Partly checked on a measured 4K ReRAM chip (32×128).
- **What they ignored or simplified:**
  - The array routes spikes; it does not do MAC or NN inference. ReRAM only.
  - The chip measurements are qualitative and come from a single chip size.
- **Authors' own limitations and future work (clues):**
  - The IR-drop analysis covers only "1" reads.
  - Their effective on/off ratio is not exact once device variation is included.
- **Parameters:**
  - Line resistance about 2.5 Ω per cell; transistor about 1.7 kΩ (22/28 nm)
  - Their rule of thumb: **"LRS > 50 kΩ, on/off > 20" is ideal.** Line resistance can be ignored below 512 rows when R_on > 10 kΩ.
  - An effective on/off ratio of about 10–20 keeps the error probability under 1e-10 at 4096 rows.
- **Why it matters to you:** Real MTJs fail **both** of their rules by a wide margin: R_P is about 3–6 kΩ and the on/off ratio is about 2–2.5. That puts numbers on why NIST says MTJ low on/off ratio and line resistance limit crossbar size. Their equations predict how fast accuracy should fall with array size, and a board with deliberately added series resistance (mux on-resistance, traces) could test that directly.

---

## Part C: Know your instrument (the ESP32 ADC)

### 5. An Integrated Analog Front-End and Offline Self-Calibration Framework for Precision ADC Linearization in Low-Cost Embedded Measurement Systems (2026)

- **Authors:** A. J. A. Naim, R. D. B. Ranaweera, J. V. Wijayakulasooriya
- **Link:** https://doi.org/10.4038/cjs.v55i5.9744 (*Ceylon Journal of Science* 55(5), CC BY 4.0)
- **What they solved:**
  - A cheap way to calibrate the ESP32 ADC. One TL431 reference and an internal DAC sweep build a piecewise-linear lookup table for each chip and channel.
  - They also add an op-amp front-end with an automatic offset-nulling loop (a 12-bit DAC plus binary search).
- **What they ignored or simplified:**
  - Only 3 units were tested. Only the abstract was readable; the full text is behind a download link.
  - No noise or ENOB figures in the abstract.
- **Authors' own limitations and future work (clues):** Not visible in the abstract.
- **Parameters:**
  - **Uncalibrated mean absolute error about 158 mV (about 4.8% of full scale). Calibrated about 18.6 mV (0.56%).**
  - Ground truth from an NI DAQ.
- **Why it matters to you:** This is a ready, cheap method to make your measurement chain trustworthy. Reviewers will ask how you know the error came from the "MTJ" and not from the ESP32.

### Engineering reference (vendor blog, not peer-reviewed)

- **Comparing ADC Performance of Espressif SoCs** (Espressif developer blog, 26 Aug 2025). https://developer.espressif.com/blog/2025/08/adc-performance/
  - **ESP32-S3:** 12-bit; DNL ±4 and INL ±8 (datasheet; the blog doesn't give units, probably LSB); 100 ksps
  - Calibrated error roughly −30 to 0 mV. **Nonlinear above about 2750 mV.** Sample-to-sample variation ±100 mV.
  - Espressif's recommendations: use the ESP-IDF curve-fitting calibration, add a 100 nF bypass capacitor at the pin, average multiple samples, and use lower attenuation.
  - For comparison, the ESP32-P4 (used by Ng et al. 2026, Map #1) is about ±15 mV across the full range.

---

## Back-of-envelope check: can an ESP32-S3 even see the MTJ difference?

*This is my own arithmetic, not from a paper.*

- Take R_P = 6 kΩ and R_AP = 15 kΩ (150% TMR), read at 0.1 V, into a TIA with a 10 kΩ feedback resistor.
- **One cell:** 16.7 µA vs 6.7 µA, which becomes **167 mV vs 67 mV**. That is a 100 mV gap against about 30 mV of calibrated S3 error, so it is readable.
- **A column of N cells:** the gap between neighbouring MAC values stays about 100 mV, but the full range grows to about N × 167 mV. With a roughly 2.7 V usable range, only about 16 rows fit before you have to cut the TIA gain. Then each step shrinks below the ADC error.
- **So:** the ESP32-S3's own ADC probably limits you to about **8–16 rows active at once** before quantization and nonlinearity dominate. That happens to match STRIDe's 8–16 row regime (Map #1). Options are averaging, the calibration from paper 5, or an external higher-resolution ADC. This trade-off is itself a measurable result for gap C.

---

## Comparison table (batch 5)

| # | Paper (year) | Topic | Device | Key params | Real hardware? | NN? | Key number |
|---|---|---|---|---|---|---|---|
| 1 | Devolder et al. (2020) | STT back-hopping | pMTJ (imec) | TMR ~80%, RA 7.8–19.9 Ω·µm² | **Yes (devices)** | No | WER 1.5% at high V; one polarity only |
| 2 | Ray et al. (2025) | SOT back-switching | SOT pillar | Δ ≈ 45, 60 nm | **Yes (devices)** | No | 550/650/750 µA: no switch / reliable / random |
| 3 | An et al. (2022) | Defect-aware training | memristor | 10 kΩ / 1 MΩ; 10–20% stuck | device only | MNIST, CIFAR-10 | +3.4–3.8% on MNIST |
| 4 | Chen et al. (2023) | Line R and leakage scaling | HfOx ReRAM | 2.5 Ω/cell; needs on/off > 20 | **Yes (4K chip)** | No | MTJs fail both rules |
| 5 | Naim et al. (2026) | ESP32 ADC calibration | ESP32 | TL431 + lookup table | **Yes (3 boards)** | No | MAE 158 → 18.6 mV |

---

## Updates to the gaps

- **Gap E (biased errors).** Now has a **physical mechanism**: back-hopping and back-switching happen in one direction and at high drive. The injection model becomes per-cell log-normal WER, asymmetric by direction, with a high-voltage error floor in one direction. Still fully testable in Colab.
- **Gap C (boundary map).** The ESP32 ADC is itself one of the boundaries. The arithmetic above suggests about 8–16 rows on the internal ADC. Chen et al.'s scaling equations give a prediction to test against.
- **Gap A (emulator).** Two practical design inputs: (1) planted shorts as realistic MTJ defects (under 1% of cells, based on NIST's 99.2% yield), and (2) the cheap ADC calibration from paper 5 as part of the method.

### Gap status after 5 batches

| Gap | Evidence | Cheapest first step |
|---|---|---|
| A: MTJ-faithful PCB emulator | Strong | Single-column breadboard: 8 cells, TIA, calibrated ESP32-S3 ADC |
| B: Low TMR + stochastic writes together | Medium | Firmware-chosen P/AP states on the same board |
| C: Map of TMR, rows active and ADC bits | Strong | Swap resistor pairs, sweep rows 1–16, compare to Roy 2022 and Chen 2023 equations |
| D: Fixes calibrated on hardware | Medium | BN re-tuning (Bhattacharjee 2023) using board-measured errors |
| E: Biased MTJ errors vs noise-aware training | Strong | Colab: asymmetric log-normal injection into a small BNN |

---

## Search strings for batch 6 (not yet run)

- Scholar: `"analog multiplexer" "on-resistance" crossbar OR "resistive network" measurement error`
- Scholar: `"binary neural network" MRAM "stuck-at" OR "short" defect MTJ yield`
- arXiv: `all:("write error rate" AND "neural network" AND asymmetric)`
- Scholar: `"IEEE Embedded Systems Letters" OR "IEEE Sensors Letters" analog in-memory computing low-cost prototype` (to find a venue)
