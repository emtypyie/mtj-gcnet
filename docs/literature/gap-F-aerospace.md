# Gap F Deep Dive: Spacecraft Guidance-and-Control Networks on MTJ-Style Analog Hardware

*Compiled 11 Dec 2026. I opened every link below while compiling. Numbers come from the papers' own text (abstract, HTML or PDF). Check them against the PDF before you cite them. Where only the abstract was readable, I say so. Gaps A to E refer to Maps #1 to #6.*

**What this document covers.** Gap F came out of Map #6. An ESA/TU Delft group ran spacecraft guidance-and-control networks (G&CNETs) on *simulated* memristor in-memory hardware. They left out MTJs and asked for real-hardware validation. This deep dive looks at four questions:

1. **The workload.** What exactly is a G&CNET (size, inputs, outputs, tasks, metrics), and could it run on a small board?
2. **The analog-IMC space papers.** What did the ESA/TU Delft papers model, and what did they leave out?
3. **MTJ radiation behaviour.** What does the open literature actually say about MTJ and MRAM under radiation?
4. **Context.** What are other onboard-AI and neuromorphic-for-space papers doing, so you know the neighbourhood a paper would sit in?

It ends with four possible sub-angles. None of them is a hypothesis yet.

---

## Part A: The workload (what a G&CNET actually is)

### A1. Closing the Gap: Optimizing Guidance and Control Networks through Neural ODEs (2024)

- **Authors:** S. Origer, D. Izzo (ESA ESTEC, Advanced Concepts Team)
- **Link:** https://arxiv.org/abs/2404.16908
- **What they solved:**
  - Behavioural cloning makes G&CNETs imitate optimal trajectories, but small per-step errors add up over a whole flight.
  - The authors fine-tune the network *through the flight dynamics* (neural ODEs), so the network is optimised for where the spacecraft actually ends up.
- **What they ignored or simplified:**
  - The visible text doesn't mention any onboard hardware, quantization or number format. The networks are floating-point software.
- **Authors' own limitations and future work:**
  - The HTML render I read cut off before the conclusion. The abstract says they compare against DAgger and discuss each method's strengths and weaknesses. **Read the conclusion in the PDF.**
- **Parameters (useful as a benchmark spec):**
  - **Network:** feedforward MLP, **3 hidden layers × 128 neurons**, softplus activations. Outputs are linear, except the landing throttle, which uses a sigmoid to stay in [0, 1].
  - **Task 1, time-optimal low-thrust transfer** from the asteroid belt to an Earth rendezvous (time of flight about 4.62 years).
    - Inputs: position and velocity (6 values).
    - Outputs: thrust direction (3 values).
  - **Task 2, mass-optimal landing on asteroid Psyche** (time of flight about 38 minutes).
    - Inputs: position, velocity and mass (7 values).
    - Outputs: throttle plus thrust direction (4 values).
  - **Metric:** final position and velocity error at the end of the flight, not classification accuracy.
    - Transfer: final error cut by 99% (single trajectory) and 70% (batch of 500).
    - Landing: position error cut by 98–99%, velocity error by 40–44%.
- **Why it matters to you:**
  - This gives you **a concrete, published network spec and two tasks** to reproduce in Colab.
  - My own arithmetic: 6×128 + 128×128 + 128×128 + 128×3 gives **about 34,000 weights**. That is far too many for one fixed-resistor board. See the "fit" note in Part E.

### A2. Optimality Principles in Spacecraft Neural Guidance and Control (2023)

- **Authors:** D. Izzo, E. Blazquez, R. Ferede, S. Origer, C. De Wagter, G. C. H. E. de Croon
- **Link:** https://arxiv.org/abs/2305.13078 (the DOI 10.1126/scirobotics.adi6421 points to *Science Robotics*. That is my inference from the DOI; I read only the abstract page.)
- **What they solved:**
  - A position paper. It argues that end-to-end G&CNETs can carry optimal control onboard, in real time.
  - It reports simulated interplanetary transfers, landings and close-proximity operations.
- **What they ignored or simplified:**
  - The abstract doesn't name any onboard hardware, network sizes or metrics.
- **Authors' own limitations and future work:**
  - They propose **drone racing** as a real-robot testbed, because a racing drone has the same limited onboard compute and similar control structure, plus more uncertainty and unmodelled effects.
- **Parameters:** none in the abstract.
- **Why it matters to you:**
  - This is the main citation for "why G&CNETs".
  - It also legitimises a **terrestrial proxy**: a drone-like control task stands in for space.

### A3. End-to-End Neural Network Based Quadcopter Control (2023)

- **Authors:** R. Ferede, G. C. H. E. de Croon, C. De Wagter, D. Izzo
- **Link:** https://arxiv.org/abs/2304.13460 (the DOI 10.1016/j.robot.2023.104588 suggests *Robotics and Autonomous Systems*. That is my inference from the DOI.)
- **What they solved:**
  - G&CNETs map quadcopter state straight to motor RPM commands, trained to fly energy-optimal paths.
  - Tested in **real flights**, including onboard estimation of model mismatch.
- **What they ignored or simplified:**
  - From the abstract, the network ran on conventional digital compute. There's no analog or in-memory angle.
- **Authors' own limitations and future work:** not on the abstract page. Read the PDF: https://arxiv.org/pdf/2304.13460
- **Parameters:** no numbers in the abstract. **Look up the network size and the flight-controller MCU in the PDF.** If the network runs on a small MCU, that anchors how big a "flyable" G&CNET can be.
- **Why it matters to you:** It proves G&CNETs run on small real hardware in a closed loop. That gives you a digital baseline to compare an analog/MTJ version against.

### A4. Comparing Behavioural Cloning and Reinforcement Learning for Spacecraft G&CNETs (2025)

- **Authors:** H. Holt, S. Origer, D. Izzo
- **Link:** https://arxiv.org/abs/2507.19535
- **What they solved:**
  - A systematic comparison of behavioural cloning (BC) and reinforcement learning (RL) for training G&CNETs on continuous-thrust trajectories.
  - Results: BC copies the expert closely but depends on how good the dataset is. RL copes better with stochastic conditions.
- **What they ignored or simplified:** the abstract mentions no hardware and no network size.
- **Authors' own limitations and future work:** the abstract only notes that BC is limited by its dataset.
- **Why it matters to you:**
  - **A possible angle:** RL-trained policies cope better with stochastic conditions. Does that robustness carry over to *hardware* noise, such as MTJ write errors and low-TMR read noise?
  - No paper I found tests this.

---

## Part B: The analog-IMC space papers (recap from Map #6, with what they left open)

### B1. Guidance and Control Neural Network Acceleration using Memristors (2024/25)

- **Authors:** Z. A. Rudge, D. Izzo, M. Fieback, A. Gebregiorgis, S. Hamdioui, D. Dold (TU Delft, ESA ACT)
- **Link:** https://arxiv.org/abs/2509.02369
- **What they solved:**
  - The first study of a G&CNET (3 hidden layers × 128 neurons, low-thrust control) on simulated PCM and RRAM in-memory hardware, using IBM AIHWKit.
- **What they ignored or simplified:**
  - **Simulation only.**
  - **No MTJ.**
  - **No radiation or temperature model.**
- **Authors' own limitations and future work:**
  - Simulation can't capture everything.
  - They list output low-pass filtering, ensembles, temporal redundancy, energy comparison against MCUs and GPUs, and **building and characterising real hardware**.
- **Parameters:**
  - Converters: 7-bit DACs, 9-bit ADCs, 8 bit-slices per weight.
  - Read noise: about 2% (PCM) and about 1% (RRAM).
  - Faults: stuck-at faults swept from 1% to 80%. At 10% faults, loss is about 0.34 without retraining and about 0.086 with it.

### B2. Memristor-Based Neural Network Accelerators for Space Applications: Temporal Averaging and SIRENs (2025)

- **Authors:** Z. A. Rudge, D. Dold, M. Fieback, D. Izzo, S. Hamdioui
- **Link:** https://arxiv.org/abs/2509.04506
- **What they solved:**
  - Bit-slicing plus layer-by-layer temporal averaging close most of the gap to digital.
  - G&CNET loss falls from about 0.07 to 0.01.
- **What they ignored or simplified:**
  - RRAM and PCM only. MRAM appears only in passing.
  - Simulation only.
- **Authors' own limitations and future work:**
  - G&CNETs are sensitive to drift and faults.
  - **Hardware validation is future work.**

**What B1 and B2 leave open, mapped onto MTJs:**

| What Rudge et al. modelled | What an MTJ version would change |
|---|---|
| Multi-level PCM/RRAM conductance with drift | MTJ cells are **binary** (P or AP), so there is no drift, but every weight needs bit-slicing |
| Read noise of about 1–2% | Low TMR (70–150%) **shrinks the gap between the two read levels**, which is a different kind of error from Gaussian read noise |
| Symmetric stuck-at faults | MTJ write errors are **asymmetric** (P→AP and AP→P differ by about 30×, Map #4) and log-normal across devices |
| No temperature model | TMR falls with temperature (100% → 70% at 125 °C, Map #6, arXiv 2309.09797) |
| No radiation model | The MTJ cell itself looks very hard to radiation, while the CMOS periphery doesn't (Part C) |

---

## Part C: MTJ and MRAM under radiation

### C1. Immunity of Nanoscale Magnetic Tunnel Junctions with Perpendicular Magnetic Anisotropy to Ionizing Radiation (2020)

- **Authors:** E. A. Montoya, J.-R. Chen, R. Ngelale, H. K. Lee, H.-W. Tseng, L. Wan, E. Yang, P. Braganca, O. Boyraz, N. Bagherzadeh, M. Nilsson, I. N. Krivorotov (UC Irvine and others)
- **Links:**
  - Journal: https://doi.org/10.1038/s41598-020-67257-2 (*Scientific Reports* 10, 10220, 2020, open access)
  - Preprint: https://arxiv.org/abs/1909.11360
  - Free copy on PubMed Central: https://pmc.ncbi.nlm.nih.gov/articles/PMC7311406/
- **What they solved:**
  - Measured TMR, field switching and current-induced switching of perpendicular MTJs (pMTJs, the kind used in STT-MRAM) before and after extreme radiation.
  - Also watched thermally driven stochastic switching *live* inside a gamma source.
- **What they ignored or simplified:**
  - Single devices only. No array, no readout periphery, no neural network.
  - The device temperature during in-situ gamma exposure was estimated, not measured.
- **Authors' own limitations and future work:**
  - Measuring temperature properly would need a chip-surface thermometer, which was beyond their scope.
  - The in-situ test covered one superparamagnetic device.
  - A 6-month cool-down from Ta-182 activation delayed post-irradiation testing.
  - They suggest pMTJs may suit **radiation-hard neuromorphic computing**.
- **Parameters:**
  - **Devices:** 1.6 nm CoFeB free layer; MgO barrier about 1.0 nm with RA ≈ 10 Ω·µm²; 60 nm circular and 50 × 150 nm² elliptical shapes.
  - **Gamma (Cs-137):** 147 kGy(SiO2) total.
  - **Mixed field (TRIGA reactor):** about 300 kGy gamma TID plus thermal neutrons at 0.8 × 10¹² cm⁻² s⁻¹ for 8 hours.
  - **Result:** TMR, switching fields and switching currents changed by less than about one standard deviation.
  - **Live test:** the switching rate changed about 10% under gamma, which they attribute to a small temperature rise (under 2 K, estimated).
  - The text gives no numeric R_P, R_AP or TMR; they're only in figures.
- **Why it matters to you:**
  - In a space crossbar, the **cell is probably not the weak point**.
  - It also shows that **stochastic switching rates are sensitive to temperature**, which ties radiation and thermal effects to your stochastic-write model (gap B).

### C2. High-Dose X-ray Radiation Induced MgO Degradation and Breakdown in STT-MTJs (2022)

- **Authors:** Q. He, H. Shi, Y. Wang, L. Cao, X. Gu, J. Wu, G. Hong, M. Li
- **Link:** https://doi.org/10.1038/s41598-022-19342-x (*Scientific Reports* 12, 18620, 2022, open access)
- **What they solved:**
  - Found the X-ray dose at which STT-MTJs *do* fail, and tied the failure to oxygen vacancies in MgO (evidence from XPS and HRTEM).
- **What they ignored or simplified:**
  - Eight devices, one dose rate, one X-ray tube setting.
  - Device level only; no circuit or NN impact.
- **Authors' own limitations and future work:**
  - The breakdown mechanism is stated as speculation.
  - Device-to-device differences are put down to process variation.
- **Parameters:**
  - **Devices:** 60 × 150 nm² elliptical; pre-radiation **TMR 159.5–179.1%** (8 devices); critical switching current about 220 µA (about 3.1 × 10⁶ A/cm²).
  - **Dose rate:** 494.7 rad(Si)/s.
  - **8 Mrad(Si):** little change.
  - **9 Mrad(Si):** incomplete switching curves; resistance collapses to about 100 Ω.
  - **10 Mrad(Si):** all devices broke down.
- **Why it matters to you:**
  - Read alongside C1, the radiation limit **depends on the stack and the radiation type**. These devices broke at about 90–100 kGy(Si) of X-rays, while C1's survived 147 kGy(SiO2) of gamma. My caveat: the units, stacks and radiation types differ, so this is a loose comparison.
  - **Board-relevant failure mode:** breakdown is a cell collapsing to about 100 Ω, which is a **hard short**. You can emulate that directly with a switch across the cell resistor. It is also the nonlinear-defect case that Map #6 (Wu 2020) warns plain resistors don't model well.

### C3. Nanoscale Memristive Devices: Threats and Solutions (survey)

- **Authors:** A. M. Hajisadeghi, J. Talafy, H. R. Zarandi (Amirkabir University of Technology)
- **Link:** https://arxiv.org/abs/2606.18978 (the arXiv ID says it was posted in 2026, but its newest references are from 2021, so the content is older)
- **What they solved:** a survey of reliability and security threats to memristive memories. It has a soft-error section on STT-RAM.
- **What they ignored or simplified:** it gives no MTJ soft-error rates and doesn't compare MTJ cells against CMOS periphery with numbers.
- **Key statements:**
  - A particle strike makes a short current pulse, modelled as a double exponential with time constants of 0.16 ns and 0.05 ns.
  - If that pulse exceeds the MTJ's switching threshold, it causes a "nonvolatile" upset.
  - **Smaller MTJs need less write current, so they are more susceptible.**
  - STT logic-in-memory is vulnerable "since using the CMOS is not avoidable".
  - For ReRAM, the vulnerable parts are the access transistor and the read/write periphery.
- **Why it matters to you:**
  - It supports a fault model in which **radiation errors in an MTJ crossbar show up mostly in the periphery**: sense amps, ADC codes, write drivers.
  - That kind of fault is **easy to inject in ESP32 firmware**, for example by flipping or perturbing ADC output codes.

---

## Part D: Context, other onboard-AI and neuromorphic-for-space work

*Shorter entries. These show the neighbourhood a gap-F paper would sit in, and that almost nobody evaluates analog IMC for space on hardware.*

### D1. Energy-Efficient Onboard Radio Resource Management for Satellite Communications via Neuromorphic Computing (2023)

- **Authors:** F. Ortiz, N. Skatchkovsky, E. Lagunas, W. A. Martins, G. Eappen, S. Daoud, O. Simeone, B. Rajendran, S. Chatzinotas
- **Link:** https://arxiv.org/abs/2308.11152
- **Solved:**
  - A spiking neural network (SNN) on **Intel Loihi 2** classifies satellite traffic demand into one of 6 payload configurations (GEO, 8 beams).
  - It reaches 99.6% test accuracy at about 3.5 mJ and about 0.12 W per example, more than 100× less power than a CNN on a Xilinx VCK5000.
- **Ignored or simplified:**
  - **Radiation tolerance isn't evaluated.**
  - Not tested in a real satellite.
  - Training ran on a GPU.
  - The CNN lost accuracy from quantization, so the comparison isn't like-for-like.
- **Future work:** adapt the SNN to SatCom constraints; add continual learning.

### D2. Performance Evaluation of Neuromorphic Hardware for Onboard Satellite Communication Applications (2024)

- **Authors:** E. Lagunas, F. Ortiz, G. Eappen, S. Daoud, W. A. Martins, J. Querol, S. Chatzinotas, N. Skatchkovsky, B. Rajendran, O. Simeone
- **Link:** https://arxiv.org/abs/2401.06911
- **Solved:** compares Loihi 2 (SNN) against a Versal VCK5000 (CNN) on three SatCom tasks: payload resource optimisation, interference detection and classification, and receive beamforming.
- **Ignored or simplified:** the abstract gives no radiation or limitations discussion. Check the PDF.

### D3. Efficient Onboard Spacecraft Pose Estimation with Event Cameras and Neuromorphic Hardware (2026)

- **Authors:** A. Rathinam, J. Lecomte, J. Reelsen, G. Lenz, A. von Arnim, D. Aouada
- **Link:** https://arxiv.org/abs/2604.04117
- **Solved:**
  - The first end-to-end spacecraft pose estimation run on BrainChip Akida V1 hardware: 17 FPS at about 0.92 W dynamic power.
  - Uses MobileNet-style networks of about 1.9M parameters with 8-bit and 4-bit quantization-aware training.
- **Ignored or simplified:**
  - **No radiation testing.** It only notes that Akida has flown in LEO, citing a press release.
  - Akida V2 results are cloud-simulated.
  - Synthetic data only.
- **Clue:** **4-bit quantization collapsed coordinate regression** (PCK fell from about 0.93 to 0.20–0.33).
  - Regression and control outputs look much more fragile to low precision than classification.
  - That points the same way for G&CNETs on low-TMR, low-ADC-bit hardware.

### D4. A Case for Application-Aware Space Radiation Tolerance in Orbital Computing (2024)

- **Authors:** M. Wang, H. Qiu, L. Xu, D. Wang, Y. Li, T. Zhang, J. Liu, H. Li
- **Link:** https://arxiv.org/abs/2407.11853
- **Solved:**
  - **Hardware-in-the-loop fault injection** on a Jetson Xavier NX from the Chaohu-1 SAR satellite payload, using bit-flip statistics from real orbit records.
  - RedNet (modified activations plus early exits) keeps the impact of radiation errors near zero.
- **Ignored or simplified:**
  - Digital DRAM only; no analog compute.
  - Classification and detection only (RESISC45, AID, DOTA).
  - Ground emulation, not in orbit.
- **Parameters:**
  - Orbit bit-flip rate about 4.76 × 10⁻⁷ per bit per day (from JASON-2 records). Cited SEU range 10⁻⁷ to 10⁻⁶ per bit per day.
  - **Realistic correlated upsets (SEU plus multi-cell upsets) caused 47.8–96.1% accuracy drops, against 0.9–1.4% for uniform random flips.**
- **Why it matters to you:**
  - Direct support for gap E's argument that **random symmetric fault models badly underestimate realistic, structured faults**.
  - It also shows that a **hardware-in-the-loop emulator is an accepted method** in space-computing papers.

### D5. Safe-NEureka: A Hybrid Modular Redundant DNN Accelerator for Onboard Satellite AI Processing (2026)

- **Authors:** Tedeschi, Ghionda, Nadalini, Tortorella, Suravi Prasad, Benini, Rossi, Conti
- **Link:** https://arxiv.org/abs/2602.04803 (the page describes it as the extended ACM JETC version of an ISVLSI 2025 paper)
- **Solved:**
  - A digital DNN accelerator that switches between dual-redundant and performance modes (GF 12 nm, 500 MHz).
  - Wrong results fall about 96% under gate-level transient and upset fault injection (100,000 Monte Carlo runs per scenario).
- **Ignored or simplified:** no beam test; fault-injection layers are small; digital only.
- **Parameters:**
  - Redundancy mode costs about 50% throughput and 88–123% more energy.
  - LEO upset rate of about 5 × 10⁻¹⁰ per bit per day is cited as background.
- **Why it matters to you:** this is the **digital baseline cost of radiation tolerance**. An analog MTJ crossbar that tolerates faults without doubling the hardware would be a comparison point. That's a framing idea, not a result anyone has shown.

### D6. Evaluating Four FPGA-Accelerated Space Use Cases for Onboard Inference (2025/26)

- **Authors:** P. Antunes, M. I. Al Hafiz, J. Ekelund, E. Dineva, G. Miloshevich, P. Gonidakis, A. Podobas (KTH, KU Leuven)
- **Link:** https://arxiv.org/abs/2603.14091
- **Solved:** space-science networks (solar magnetograms, X-ray flux, particle events, plasma regions) on an AMD ZCU104 FPGA, with up to 34× speedup over CPU.
- **Ignored or simplified:**
  - **Radiation isn't evaluated.**
  - INT8 post-training quantization degraded accuracy, and quantization-aware training wasn't tried.
- **Future work:** quantization and mixed-precision studies; mitigating radiation-induced faults.

### Supporting read

- **Spiking Monocular Event-Based 6D Pose Estimation for Space Application** (Courtois, Miramond, Pegatoquet, 2025). https://arxiv.org/abs/2501.02916. A 0.6M-parameter SNN for spacecraft pose estimation. It is less accurate than an ordinary ANN (about 21 cm and 14° against 9 cm and 8°). **Testing on neuromorphic hardware is future work.**

---

## Part E: Comparison table (gap F batch)

| # | Paper (year) | Topic | Device or platform | Key parameters | Real hardware? | Network / task | Key point for you |
|---|---|---|---|---|---|---|---|
| A1 | Origer & Izzo (2024) | Neural-ODE G&CNET training | software | 3 × 128 MLP; 6→3 and 7→4 | No | Asteroid-belt transfer; Psyche landing | **Benchmark spec**; about 34k weights; metric is final-state error |
| A2 | Izzo et al. (2023) | G&CNET position paper | software | — | No | Transfers, landing, proximity ops | Drone racing as a real-robot proxy |
| A3 | Ferede et al. (2023) | G&CNET quadcopter control | real drone | check PDF | **Yes (flights)** | State → RPM | Digital closed-loop baseline |
| A4 | Holt et al. (2025) | BC vs RL G&CNETs | software | — | No | Continuous-thrust transfers | Is RL robustness also hardware-noise robustness? |
| B1 | Rudge et al. (2024/25) | G&CNET on memristor IMC | PCM, RRAM (simulated) | 7b DAC, 9b ADC, 8 slices; 1–2% noise | No | 3 × 128 G&CNET | No MTJ, radiation or temperature; asks for hardware |
| B2 | Rudge et al. (2025) | Temporal averaging | RRAM, PCM (simulated) | loss 0.07 → 0.01 | No | G&CNET, geodesyNet | Hardware validation is future work |
| C1 | Montoya et al. (2020) | pMTJ under gamma and neutrons | pMTJ devices | 147 kGy gamma; ~300 kGy TRIGA; RA 10 Ω·µm² | **Yes (devices)** | — | MTJ cell is radiation-hard |
| C2 | He et al. (2022) | MTJ X-ray breakdown | STT-MTJ devices | TMR 160–179%; breakdown at 9–10 Mrad(Si) → ~100 Ω | **Yes (devices)** | — | Breakdown is a hard short you can emulate |
| C3 | Hajisadeghi et al. | Memristive threats survey | STT-RAM, ReRAM | strike pulse 0.16 / 0.05 ns | No | — | Periphery is the soft-error weak point |
| D1 | Ortiz et al. (2023) | SNN SatCom resource management | Loihi 2 | 99.6%; ~3.5 mJ per example | **Yes (chip)** | 6-class classification | No radiation evaluation |
| D2 | Lagunas et al. (2024) | Neuromorphic SatCom benchmark | Loihi 2, Versal | — | **Yes (chip)** | 3 SatCom tasks | Context |
| D3 | Rathinam et al. (2026) | Pose estimation on Akida | Akida V1 | 17 FPS; 0.92 W; 4-bit collapse | **Yes (chip)** | Keypoint regression | Regression is fragile at low precision |
| D4 | Wang et al. (2024) | Radiation-aware orbital DNNs | Jetson payload (HIL) | 4.76e-7 flips per bit per day | **Yes (HIL emulator)** | ResNet, DenseNet, YOLOv5 | Structured faults ≫ random faults |
| D5 | Tedeschi et al. (2026) | Redundant DNN accelerator | GF 12 nm (synthesised) | −96% errors; +88–123% energy | No (gate-level) | MobileNet-V1, ResNet-8 | Digital cost of radiation tolerance |
| D6 | Antunes et al. (2025/26) | FPGA space inference | ZCU104 | up to 34× speedup | **Yes (FPGA)** | 6 space-science networks | No radiation; INT8 degradation |

**What the table shows:**

- **No paper puts a G&CNET on MTJ hardware.** None runs a G&CNET on any *physical* analog crossbar.
- Every space G&CNET paper measures **closed-loop final-state error**. Every MTJ-IMC paper in Maps #1–6 measures **classification accuracy** (MNIST, CIFAR).
- That mismatch is itself a gap. Nobody has shown how MTJ flaws affect a *control* metric.

---

## Part F: Will it fit on your board? (my own arithmetic, not from any paper)

- **Full G&CNET** (3 × 128, from A1): about 34,000 weights. If you bit-slice them onto binary MTJ cells the way Rudge used 8 slices, that's about 270,000 cells. **A discrete PCB can't hold that as fixed resistors.**
- **A switched-cell tile works instead.** An MTJ cell is binary, so each emulated cell can be an R_P resistor and an R_AP resistor with an analog switch the ESP32 controls.
  - Writing a cell becomes setting the switch. A stochastic write error becomes the firmware deliberately leaving the switch in the wrong state, with an asymmetric, log-normal probability (gaps B and E).
  - A 16 × 16 tile (256 cells) would need about 1,000 tile reloads per inference for the full network. That's fine for **offline evaluation** of trajectories, but **not real-time control**. Say so openly in a paper.
- **Two cheaper options:**
  - **(a) A shrunken G&CNET.** For example 6 → 16 → 16 → 3, about 400 weights. *Whether a network that small can still fly the transfer or landing to acceptable error is an open question no paper answers. It's a Colab experiment worth running first.*
  - **(b) Hardware-calibrated simulation.** Measure the tile's real error statistics (column-current error against TMR, rows switched on, ADC bits, mux on-resistance) and inject them into the full software network. This is gap D's method, applied to a control task.
- **Temperature without a thermal chamber:** switch R_AP between values that give 150%, 100% and 70% TMR, standing in for room temperature down to the 125 °C point from Map #6.
- **Radiation without a beam:**
  - Cell breakdown (C2) becomes a switch shorting the cell to about 100 Ω.
  - Periphery upsets (C3, D4) become firmware perturbing ADC output codes, either randomly or in clusters.
  - The cell staying healthy (C1) is the baseline.
- **Converter budget:** Rudge used 9-bit ADCs. Map #5 estimated the ESP32-S3's internal ADC supports about 8–16 active rows. An external ADC may be needed to match their 9 bits honestly.

---

## Part G: Possible sub-angles within gap F (exploratory; nothing locked in)

| Sub-angle | Question it asks | Evidence it rests on | Cheapest first step | Needs board? |
|---|---|---|---|---|
| **F1: MTJ-faithful G&CNET in software** | How much worse is final-state error with binary low-TMR cells and asymmetric write errors than with Rudge's PCM/RRAM models? | B1, B2 (no MTJ); Maps #4–5 (asymmetric, log-normal WER) | Colab: reproduce the A1 3 × 128 transfer network, then add an MTJ noise model (AIHWKit custom device or plain PyTorch) | No |
| **F2: Thermal envelope as a TMR sweep** | Does a G&CNET still land within tolerance as TMR falls from 150% to 70%? | Map #6 (Chen 2309.09797); B1 has no temperature model | F1 plus a TMR sweep; then R_AP switching on a single-column board | Optional |
| **F3: Radiation where it actually hits** | If the MTJ cells survive (C1) but the periphery flips ADC codes (C3, D4), which matters more for control error: cell shorts or periphery upsets? | C1, C2, C3, D4 | Software fault injection at two levels: cell (short to ~100 Ω) and periphery (ADC-code flips, random against clustered) | No (board version later) |
| **F4: First physical analog G&CNET in the loop** | Does a measured switched-resistor MTJ tile reproduce the simulated degradation? This answers B1 and B2's call for hardware. | B1, B2 future work; D4 shows HIL is accepted | Single-column tile (gap A) running the last layer of a shrunken G&CNET | **Yes** |

**How these relate to gaps A–E:**

- F1 is **gap E** applied to a control task.
- F2 is **gap C** with an aerospace operating range.
- F4 is **gap A** with a domain hook.
- F3 is the only genuinely new piece. It is also the most "aerospace" one.

You can start F1 and F3 today, with no hardware and no budget.

---

## Search strings for next time (not yet run)

- arXiv: `all:"guidance and control" AND all:(quantization OR "fixed-point" OR microcontroller)` (to find G&CNETs already deployed on small MCUs, with sizes)
- Scholar: `MRAM "heavy ion" "single event" sense amplifier STT 2019..2026` (periphery upset rates; most are behind IEEE TNS paywalls, so look for author copies)
- Scholar: `"Everspin" OR "Avalanche" MRAM radiation test report` (commercial MRAM rad-test data; often in NASA NEPP reports on nepp.nasa.gov)
- arXiv: `all:"stochastic" AND all:"magnetic tunnel junction" AND all:temperature AND all:"switching probability"` (how write-error rate changes with temperature, for F2)
- Scholar: `ESA "Advanced Concepts Team" G&CNET onboard hardware` and the ACT project page https://www.esa.int/gsp/ACT/projects/gecnets/ (I found this page in search results but did not open it)
