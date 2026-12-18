# MTJ Crossbar Literature Map #7: Realistic MTJ Defect Models and the "Symmetric Errors" Assumption in Robust Training

*Compiled 11 Dec 2026. Every link below was opened and read. Numbers come from the papers' text, so check them against the PDF before you cite them. Gap letters A–F refer to Maps #1–#6. Radiation and aerospace topics are covered in the separate Gap F thread (gap-F-aerospace.md), so they are left out here.*

---

## Part A: How real MTJ defects behave, and how to emulate them

### 1. Defect and Fault Modeling Framework for STT-MRAM Testing (2019/2021)

- **Authors:** L. Wu, S. Rao, M. Taouil, G. Cardoso Medeiros, M. Fieback, E. J. Marinissen, G. S. Kar, S. Hamdioui (TU Delft, imec)
- **Venue:** *IEEE Trans. Emerging Topics in Computing* 9(2):707–723. Accepted 2019. DOI: https://doi.org/10.1109/TETC.2019.2960375
- **Open-access copy (accepted manuscript):** https://repository.tudelft.nl/file/File_d65cb705-cd39-48d6-9a22-dd08e63a97cb
- **What they solved:**
  - A "device-aware" defect model: defects are modelled by changing the MTJ's physical parameters, not by bolting on a resistor.
  - Applied to **MgO pinholes**. A pinhole is a parallel path with breakdown RA, so it lowers R_P **and** shrinks TMR at the same time.
  - Fitted to measured 60 nm pMTJ data.
  - Shows that resistor-style defect models miss **five fault groups** that pinholes produce.
- **What they ignored or simplified:**
  - Only single-cell static faults; dynamic and multi-cell faults are out of scope.
  - Simulation on a 2×2 array with 45 nm peripherals.
  - The breakdown RA is fitted from limited stress data. Pinhole location and shape are assumed negligible.
- **Authors' own limitations and future work (clues):**
  - Apply the method to other MTJ defects.
  - Gather more silicon defect data to learn defect rates and mechanisms.
  - Build closer collaboration between the device, process and test communities.
- **Parameters:**
  - Design target: R_P ≈ 2 kΩ, R_AP ≈ 5 kΩ, TMR ≈ 150%
  - Defect-free: RA 4.52 Ω·µm², TMR 139%; breakdown RA 0.41 Ω·µm²
  - **Measured and simulated pinhole progression (pinhole area as % of device area → R_P, TMR):**

    | Pinhole area | R_P | TMR |
    |---|---|---|
    | 0% | 2.27 kΩ | 139% |
    | 0.15% | 1.83 kΩ | 133% |
    | 0.23% | 1.72 kΩ | 129% |
    | 2.8% | 0.59 kΩ | 23% |

  - Pinholes between 0.04% and 0.35% give **hard-to-detect** faults: the cell still reads, but R_AP is out of spec or the readout is random.
  - In a 400k-cycle stress test, 3 of 4 defective devices broke down within 40 cycles.
- **Why it matters to you:**
  - This settles the caveat from Map #6. A single resistor is a poor model of a pinhole across bias and over time. **At a fixed read voltage, though, a pinholed cell is just a cell with a lower R_P and a smaller TMR.**
  - So the board can emulate **graded pinhole defects as resistor pairs** taken from the table above. For example, 1.83 kΩ and about 4.26 kΩ gives the 0.15% pinhole case; R_AP = R_P × (1 + TMR) is my arithmetic.
  - That gives a principled, literature-backed defect model instead of random "stuck-at" cells. The hard-to-detect middle range is the interesting part: those cells pass testing but quietly bias the MAC.

### 2. Device-Aware Test for Back-Hopping Defects in STT-MRAMs (2023)

- **Authors:** S. Yuan, M. Taouil, M. Fieback, H. Xun, E. J. Marinissen, G. S. Kar, S. Rao, S. Couet, S. Hamdioui (TU Delft, imec)
- **Venue:** DATE 2023 (best paper award candidate)
- **Link:** https://past.date-conference.com/proceedings-archive/2023/DATA/560.pdf (open PDF in the DATE archive)
- **What they solved:**
  - Turns back-hopping (Devolder 2020, Map #5) into a **device-aware defect model** calibrated to measured WER. The model is in Verilog-A.
  - Derives "write oscillating faults" from it, and proposes a march test plus a design-for-test circuit that catches the first hop.
- **What they ignored or simplified:**
  - Single-cell only. Only the top reference layer is allowed to switch, and interface effects are ignored.
  - The page gives no R_P, R_AP or TMR values.
- **Authors' own limitations and future work (clues):**
  - Detecting it needs about 70n test length for 99% detection at 12% WER.
  - The P/AP resistance ratio is small during writes, which makes detection hard. They plan to develop the design-for-test idea further.
- **Parameters:**
  - Measured on fabricated MTJs: 1000 trials per pulse condition, in both P→AP and AP→P directions
  - 60 nm devices; 7 ns pulses; write voltage swept to about ±1.3–1.4 V
  - The defect-free target is WER < 1e-6. For the defective device, **WER rises at high write voltage**.
  - Writing 0 over an existing 0 is the most sensitive operation; it fails for every defect size.
- **Why it matters to you:** It independently confirms the Map #5 picture: some MTJs fail *more* when driven harder, and the effect depends on the operation and direction. For gap E, a realistic error model needs a small fraction of "back-hopping cells" whose error **rises** with write strength, on top of normal cells whose error falls.

---

## Part B: Robust-training methods all assume symmetric errors (core evidence for gap E)

### 3. CRAFT: Criticality-Aware Fault-Tolerance Enhancement Techniques for Emerging Memories-Based DNNs

- **Authors:** Nguyen, Imran, Choi, Yang
- **Link:** https://arxiv.org/abs/2302.03862 (no venue on the page; an earlier version of two of its techniques is cited as DAC 2021)
- **What they solved:**
  - Cheap protection against stuck-at faults in NVM-stored weights: address remapping within a block, weight inversion, and swapping critical bits.
  - Storage overhead is about 1.17%, and robustness improves by up to about 10⁴× on CIFAR-10.
- **What they ignored or simplified:**
  - **Faults are uniform random, and stuck-at-0 and stuck-at-1 are treated together**, with no asymmetry.
  - ReRAM and PCM only; MRAM is not mentioned.
  - Inference only; PyTorch fault injection, with no silicon.
- **Authors' own limitations and future work (clues):**
  - The authors say real arrays show row and column clustering that their uniform model doesn't capture.
  - Bit criticality was analysed only on ResNet-18.
  - Future work: finer-grained remapping, and combining with ECC.
- **Parameters:**
  - ResNet-18 on CIFAR-10: baseline breaks above BER of about 2e-6, CRAFT holds error under 10% to about 2e-4
  - ResNet-50 on ImageNet: CRAFT holds to about 5e-3
  - Note: the speed-up figures are inconsistent across sections of the paper.

### 4. Negative Feedback Training: A Novel Concept to Improve Robustness of NVCIM DNN Accelerators

- **Authors:** Y. Qin, Z. Yan, W. Wen, X. S. Hu, Y. Shi
- **Link:** https://arxiv.org/abs/2305.14561 (v3, no venue on the page)
- **What they solved:**
  - Adds feedback terms from extra forward passes to the training loss. It beats ordinary Gaussian noise-injection training by up to 46.7% (VGG-8 on MNIST) and about 16–20% (ResNet-18 on CIFAR-10 and CIFAR-100).
- **What they ignored or simplified:**
  - **Variation is zero-mean, symmetric Gaussian, uncorrelated between devices.**
  - RRAM only, 8-bit weights on 2-bit devices.
- **Authors' own limitations and future work (clues):**
  - The authors say the method "can be adapted" to other noise distributions **but show no such result**.
  - The extra forward passes cost time and energy.
- **Parameters:**
  - σ_d up to 0.4
  - VGG-8 and ResNet-18 on MNIST, CIFAR-10, CIFAR-100 and Tiny ImageNet
  - Ablation (ResNet-18, CIFAR-10, σ = 0.3): OVF 63.5%, IRS 65.8%

### 5. MCEL: Margin-Based Cross-Entropy Loss for Error-Tolerant Quantized Neural Networks

- **Authors:** M. Yayla, A. Kumar (Ruhr-Universität Bochum)
- **Link:** https://arxiv.org/abs/2603.05048 (no venue on the page)
- **What they solved:**
  - A loss function that widens the margin between the top two output logits, making 2-, 4- and 8-bit networks and BNNs tolerate weight bit flips **without injecting errors during training**.
  - +15.3% accuracy at 1% BER on FashionMNIST with 4-bit weights.
- **What they ignored or simplified:**
  - **States outright that flips are equally likely in both directions (0→1 and 1→0).**
  - Not tied to a specific memory device. No stuck-at faults.
- **Authors' own limitations and future work (clues):**
  - Smaller gains at 8 bits. Classification only.
  - Future work: extending the idea to tasks without class logits.
- **Parameters:**
  - VGG3 on FashionMNIST, VGG7 on SVHN, MobileNetV2 on CIFAR-10, ResNet-18 on Imagenette
  - BNN variants of VGG3 and VGG7
- **Why papers 3–5 matter to you:** Together with RandBET (Map #6) and the straight-through-estimator method (Map #2), that makes **five recent robustness methods that all assume symmetric, zero-mean or uniform errors**. Meanwhile MTJ measurements show about 30× directional asymmetry (Map #4), back-hopping floors (Map #5) and graded pinholes (paper 1). Nobody has benchmarked these methods under a realistic MTJ error model. This is now the **best-documented gap** in the whole map, and the first step needs only Colab.

---

## Pointer (covered in the Gap F thread)

- **High-dose X-ray radiation-induced MgO degradation and breakdown in STT-MTJs** (He et al., *Scientific Reports* 12:18620, 2022). https://doi.org/10.1038/s41598-022-19342-x. Devices are fine at 8 Mrad(Si) and fail at 10 Mrad(Si). Mentioned only because it touches MgO defects; the aerospace analysis is in the separate Gap F thread.

---

## Comparison table (batch 7)

| # | Paper (year) | Topic | Device | Error/defect model | Symmetric? | Real data? | Key number |
|---|---|---|---|---|---|---|---|
| 1 | Wu et al. (TETC, 2019/21) | Pinhole defect model | pMTJ 60 nm | R_P and TMR fall together with pinhole area | n/a | **Yes (devices)** | 2.27 kΩ/139% → 0.59 kΩ/23% |
| 2 | Yuan et al. (DATE 2023) | Back-hopping defect test | STT-MTJ | WER rises at high write voltage | **No (operation- and direction-dependent)** | **Yes (devices)** | 0w0 fails for all defect sizes |
| 3 | Nguyen et al. (CRAFT) | Stuck-at protection | ReRAM/PCM | uniform SA0/SA1 | Yes (assumed) | No | ~10⁴× robustness |
| 4 | Qin et al. (NFT) | Noise-robust training | RRAM | zero-mean Gaussian | Yes (assumed) | No | up to +46.7% |
| 5 | Yayla & Kumar (MCEL) | Margin loss for bit flips | generic NVM | uniform flips | **Yes (stated)** | No | +15.3% at 1% BER |

---

## Updates to the gaps

- **Gap E is now the best-supported gap.** Five methods assume symmetric errors (Feng 2025, Stutz 2021, CRAFT, NFT, MCEL), while MTJ measurements show directional asymmetry, back-hopping and graded pinholes. A clean benchmark would compare the five methods under a symmetric model and under an MTJ-realistic error model with the same average error rate.
- **Gap A, the defect model for the board.** Pinholes can be emulated as resistor pairs taken from the published measured progression in paper 1, which you can cite. Hard shorts can be a resistor of about 100–600 Ω. Back-hopping can be emulated in firmware (an error rate that rises with the commanded write strength). Resistors can't capture behaviour that depends on bias or changes over time, so the method section should say that.
- **Gaps A and E together.** The firmware can write with the realistic error model while the board measures the real analog readout. The same experiment then tests "does the method survive realistic MTJ errors" and "does it survive a real readout chain".

### Gap status after 7 batches

| Gap | Evidence | Cheapest first step |
|---|---|---|
| A: MTJ-faithful PCB emulator | Strong | 8-cell column; healthy, pinhole and short cells as resistor pairs |
| B: Low TMR + stochastic writes together | Medium | Firmware P/AP choice on the same board |
| C: Map of TMR, rows active and ADC bits (+ temperature) | Strong | Swap R_AP for TMR 70–150%; rows 1–16 |
| D: Fixes calibrated on hardware | Medium | BN re-tuning on board-measured errors |
| E: Robust training under realistic MTJ errors | **Strongest** | Colab: 5 methods × symmetric vs MTJ-realistic errors, small BNN |
| F: Aerospace application | Separate thread | See gap-F-aerospace.md |

---

## Search strings for batch 8 (not yet run)

- Scholar: `"error model" MRAM "neural network" asymmetric "write error" benchmark`
- Scholar: `"fault injection" framework PyTorch "stuck-at" MRAM binary neural network`
- arXiv: `all:("device-aware test" AND MRAM)`
- Scholar: `"intermediate state" OR "subpar" MTJ resistance distribution measured array`
