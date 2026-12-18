# MTJ Crossbar Literature Map #8: Readout Without a Good ADC, and the Resistance-Scale Question

*Compiled 11 Dec 2026. Every link below was opened and read. Numbers come from the papers' text, so check them against the PDF before you cite them. Gap letters refer to Maps #1–#7. Gap E (robust training under asymmetric errors) and gap F (aerospace) now have their own threads, so this batch leaves them out.*

---

## Part A: Should the MTJ resistance be high or low?

### 1. High-Accuracy, High-Performance In-Memory Computing with High-Resistance Spin-Orbit Torque (SOT) Magnetic Memory (2026)

- **Authors:** F. Carletti, M. Y. Song, E. Ambrosi, C. Y. Hu, C. F. Hsu, P. Mannocci, G. L. Chen, I. J. Wang, K. M. Chen, Y. C. Hsin, M. Farronato, X. Y. Bao, D. Ielmini (Politecnico di Milano, TSMC)
- **Venue:** *IEEE Trans. Electron Devices* 73(1), Jan 2026
- **Open-access copy:** https://re.public.polimi.it/retrieve/29a61724-f721-419a-8329-64c8c0af1aa2/2026_ted_sot.pdf (institutional repository)
- **What they solved:**
  - The usual complaint is that MTJs are too low-resistance, so array currents are high and IR drop is bad. This paper makes the cells **high-resistance on purpose** by raising the resistance-area product (RA), which puts them in the MΩ range.
  - With measured device statistics plus quantization-aware training of binary-activation, ternary-weight networks, a 5% die-to-die variation costs **no accuracy**.
- **What they ignored or simplified:**
  - Network accuracy is simulated using measured variation statistics. There is no network running on an array.
  - No measured array size is given. IR drop is simulated with a 10 Ω parasitic.
  - Other memory types are compared using literature values.
- **Authors' own limitations and future work (clues):**
  - Worst area and lowest density of the memories compared. No multi-level storage.
  - Accuracy falls once write error rate goes above about 5–10%.
  - Measurements within a single die would be needed to shrink the accuracy drop further.
- **Parameters:**
  - TMR median about **170%**
  - G_P about 660 nS, so R_P is about 1.5 MΩ
  - **R_AP falls slightly as read voltage rises** (non-ohmic); R_P is ohmic
  - Cycle-to-cycle σ about 0.1%; die-to-die σ/µ about 5% across 64 dies
  - Endurance above 10¹³ cycles; switching works down to 5 ns pulses
  - **MΩ cells let arrays up to 256×256 ignore IR drop**
  - Readout: differential ternary weights; binary activations read with a sense amp or comparator
  - Networks: FC, LeNet-5 and VGG-9 on MNIST and CIFAR-10
- **Why it matters to you:**
  - This sits in **tension** with Roy, Patil & Shanbhag 2022 (Map #2). Roy et al. say crossbar SNR depends on the on/off contrast, not on absolute resistance. Carletti et al. say absolute resistance matters because of IR drop and parasitics.
  - Both are simulations. On a **discrete board** this is easy to test: build the same TMR at 6 kΩ/15 kΩ and at 1.5 MΩ/4 MΩ, with the same mux and traces, and measure which one gives the better MAC.
  - The trade-off: high resistance makes mux on-resistance negligible (Map #6), but currents fall to tens of nA, so TIA noise and op-amp bias current start to dominate.
  - This could be a clean **extension of gap C**: absolute resistance scale versus contrast, measured.

---

## Part B: Readout alternatives that suit a microcontroller

### 2. HCiM: ADC-Less Hybrid Analog-Digital Compute in Memory Accelerator for Deep Learning Workloads

- **Authors:** S. Negi, U. Saxena, D. Sharma, K. Roy (Purdue)
- **Link:** https://arxiv.org/abs/2403.13577 (no venue on the page)
- **What they solved:**
  - Each column's partial sum is read by **one comparator (binary) or two comparators (ternary)** instead of an ADC.
  - A small digital compute-in-memory block then applies learned scale factors.
  - Energy falls by up to 28× compared with a 7-bit ADC design and 12× compared with a 4-bit one.
- **What they ignored or simplified:**
  - SRAM crossbars, not MRAM. Simulation only (65 nm schematic plus a PUMA system simulator).
  - The comparators are treated as ideal: no comparator offset or noise is modelled.
- **Authors' own limitations and future work (clues):**
  - Binary partial sums lose about 2% on ResNet-20.
  - The ternary version has about 11% more latency than a flash-ADC design.
  - Smaller crossbars mean more partial-sum data has to move around.
- **Parameters:**
  - Crossbars of 128×128 and 64×64
  - ResNet-20 on CIFAR-10: 92.26% with a 7-bit ADC, 88.80% ternary, 86.30% binary
  - Wide ResNet-20: 93.80%, 92.03%, 91.90%
- **Why it matters to you:**
  - Comparator readout is the cheapest possible readout on a PCB: a dual comparator IC plus GPIO pins, no ADC at all.
  - Liu 2025 (Map #1), Gu 2024 (Map #1) and Carletti (paper 1) also use comparators for MTJ BNNs.
  - **Nobody has measured how real comparator offset, together with low MTJ contrast, affects these comparator-only designs.** That fits gaps A and C directly. It also sidesteps the 8–16 row limit of the ESP32's ADC (Map #5).

### 3. Input Sparsity Aware In-Memory Computing Macro Based on SOT-MRAM Multi-Level Cell for Efficient DNN Acceleration (2026)

- **Authors:** C. Wang, Q. Gao, X. Guo, Z. Tong, Z. Wang, W. Zhao (Beihang)
- **Venue:** DATE 2026
- **Link:** https://past.date-conference.com/proceedings-archive/2026/DATA/854.pdf (open PDF in the DATE archive)
- **What they solved:**
  - **Time-domain readout.** Each column's bit line discharges through the cells, and a self-terminating time-to-digital converter (TDC) measures how long that takes. The clock stops once the output flips, which saves energy when inputs are sparse.
- **What they ignored or simplified:**
  - Simulation only (Monte Carlo, 28 nm).
  - **Assumes TMR of 300%**, about twice what measured devices show (150–170%).
  - Doesn't work for XNOR operations.
- **Authors' own limitations and future work (clues):** Results depend on simulated devices at the assumed TMR.
- **Parameters:**
  - 64×64 weight array plus a 64×64 compensation array
  - 0.63-bit mean error at 300% TMR
  - 6389 1-bit TOPS/W at 50% input sparsity and 8426 at 90%
- **Why it matters to you:**
  - Time-domain readout maps naturally onto a microcontroller. Let an RC node discharge through the column, and time the threshold crossing with a GPIO interrupt or timer capture. That is a resolution-versus-time trade that **avoids the ESP32 ADC's nonlinearity** (Map #5).
  - Open questions: how well does it work at **realistic TMR of 100–170%**, and with real comparator and timer jitter? This adds a readout-architecture axis to gap C.

---

## Part C: A board-level MTJ experiment to learn from

### 4. Experimental Demonstration of Magnetic Tunnel Junction-Based Computational Random-Access Memory

- **Authors:** Y. Lv, B. R. Zink, R. P. Bloom, H. Cılasun, P. Khanal, …, J.-P. Wang (U. Minnesota, U. Arizona)
- **Link:** https://arxiv.org/abs/2312.14264
- **Journal:** Not shown on the page. To find the published version, search Google Scholar for: `"Experimental demonstration of magnetic tunnel junction-based computational random-access memory"`
- **What they solved:**
  - The **first experimental computational RAM**: logic gates and a 1-bit full adder computed inside real MTJs.
  - They also project accuracy for multi-bit adders and a 4×4 dot product.
- **What they ignored or simplified:**
  - A 1×7 array only. The 7 MTJs were **hand-picked from up to 56** to minimize variation, and each was given its own bias field to equalize its R–V curve.
  - Drift from temperature and field was discussed but not measured.
- **Authors' own limitations and future work (clues):**
  - Accuracy is well below CMOS, and multi-input majority gates are worse.
  - Future work: TMR of 200–300%, error correction, and CMOS-integrated arrays.
- **Parameters:**
  - TMR about 100–109%; 100–120 nm pillars; write error rate under 1.5e-4
  - Gate accuracy: NAND 99.4% mean; MAJ3 86.5% mean (78.0% worst); MAJ5 75% mean (56% worst)
  - Projected 4×4 dot product: 89% at 109% TMR. Projected 4-bit adder: 97.2% at 109% TMR, rising to 99.997% at 300%.
  - **Setup: a battery-powered main board talking to a LabVIEW PC over Bluetooth, to electrically isolate the MTJs**
- **Why it matters to you:**
  - Even a top MTJ lab ran this on a **small custom board, battery-powered, with a wireless link**, and still had to cherry-pick devices. That is a practical tip (power the analog side from a battery, isolate the USB or use the ESP32's own wireless) and good justification for emulation.
  - The rapid fall in accuracy for wider majority gates (NAND, then MAJ3, then MAJ5) is the same phenomenon as rows-active scaling in gap C, measured on real MTJs.

---

## Supporting read

- **Towards Efficient In-memory Computing Hardware for Quantized Neural Networks: State-of-the-art, Open Challenges and Perspectives** (O. Krestinskaya, L. Zhang, K. N. Salama, 2023). https://arxiv.org/abs/2307.03936. The DOI prefix suggests *IEEE Trans. Nanotechnology*. I could only read the abstract. It gives a roadmap and design requirements for QNNs on IMC hardware. It's worth reading the full PDF for the related-work section of your paper.

---

## Comparison table (batch 8)

| # | Paper (year) | Topic | Device | TMR / R | Readout | Real hardware? | NN / dataset | Key number |
|---|---|---|---|---|---|---|---|---|
| 1 | Carletti et al. (TED 2026) | High-RA SOT-MRAM for IMC | SOT-MRAM (TSMC) | 170%; R_P ~1.5 MΩ | sense amp / comparator | devices (64 dies) | LeNet-5, VGG-9 / MNIST, CIFAR-10 | 5% D2D causes no accuracy loss |
| 2 | Negi et al. (HCiM) | Comparator partial sums | 8T-SRAM | n/a | 1–2 comparators | No | ResNet-20 / CIFAR-10 | 92.3% (7-bit ADC) → 88.8% ternary |
| 3 | Wang et al. (DATE 2026) | Time-domain TDC readout | SOT-MRAM MLC | **300% assumed** | TDC | No | n/a | 0.63-bit mean error |
| 4 | Lv et al. (CRAM demo) | Logic inside real MTJs | pMTJ | ~100–109% | custom board | **Yes (1×7)** | adder, dot product (projected) | MAJ5 75% mean, 56% worst |

---

## Updates to the gaps

- **Gap C gains two new axes:**
  1. **Absolute resistance scale.** kΩ versus MΩ cells at the same TMR. Roy 2022 and Carletti 2026 point in different directions, both simulation only, and a board can settle it.
  2. **Readout architecture.** ADC (ESP32 internal or external), comparator-only (HCiM style), or time-domain (TDC style), compared at realistic TMR of 100–170%.
- **Gap A, practical method tips.** Battery-powered, isolated analog section (Lv et al.). Use the cell-selection and bias-trimming approach as the "emulation" argument: real MTJ arrays need cherry-picking, while resistors give controlled, repeatable statistics.

### Gap status after 8 batches

| Gap | Evidence | Cheapest first step | Thread |
|---|---|---|---|
| A: MTJ-faithful PCB emulator | Strong | 8-cell column; healthy, pinhole and short cells as resistor pairs; battery-isolated | this one |
| B: Low TMR + stochastic writes together | Medium | Firmware P/AP choice on the same board | this one |
| C: Boundary map (TMR × rows × readout × resistance scale × temperature) | Strong | Same column at kΩ and MΩ scale; ADC vs comparator vs RC-timing readout | this one |
| D: Fixes calibrated on hardware | Medium | BN re-tuning on board-measured errors | this one |
| E: Robust training under realistic MTJ errors | Strongest | Colab benchmark | **separate thread** |
| F: Aerospace application | — | — | **separate thread** |

---

## Search strings for batch 9 (not yet run)

- Scholar: `"time-domain" readout "in-memory computing" microcontroller OR "RC discharge" resistive`
- Scholar: `"comparator offset" "binary neural network" "in-memory" accuracy`
- Scholar: `transimpedance amplifier noise "nA" "high resistance" crossbar readout`
- arXiv: `all:("high-RA" OR "high resistance") AND all:MRAM AND all:"in-memory"`
