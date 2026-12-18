# Gap F Novelty Check (round 1)

*Run on 11 Dec 2026 from the search strings in Section 8 of gap-F-lock-in.md.*

## Verdict: the lock-in still holds

I found **no paper** that runs a spacecraft guidance-and-control network (G&CNET) in **closed loop** on a model of analog in-memory hardware. I also found none that runs any control network on **MTJ** crossbar weights.

The closest work is unchanged: Rudge et al. That work now has a journal version, and it is **still open-loop only**.

**Caveat:** this covers only the open web, arXiv-indexed and open-access sources. Paywalled IEEE, ACM and AIAA conference papers are still unchecked. See "Still needed from you" below.

---

## What I searched

| Search | Tool | Result |
|---|---|---|
| G&CNET + memristor / MRAM / in-memory, closed-loop trajectory | Web search (thorough mode) | Only Rudge 2509.02369 and 2509.04506 plus mirror and review pages |
| Rudge / Izzo / Dold follow-ups 2026 | Web search; Rudge's alphaXiv author page | No closed-loop follow-up (details below) |
| "Analog in-memory computing" + neural network controller + closed loop | Web search | No control-task matches (false positives below) |
| MTJ / STT-MRAM crossbar + controller / control policy / robot / spacecraft / drone | Web search | No match. One spintronic aerospace paper, but it isn't about control (below) |
| Spintronic / MRAM accelerator + space GNC + radiation | Web search | Same aerospace paper, not control |
| Memristor crossbar + flight / attitude control / guidance + non-idealities (aimed at IEEE Xplore) | Web search | Only Rudge again; general crossbar papers |
| G&CNET + quantization / fixed-point / noise robustness | Web search | No G&CNET hardware paper apart from Rudge |
| Memristor controller + closed-loop trajectory error (quadrotor, pendulum, lander) | Web search | Only conventional digital neural-network control papers |

### Searches I could not run

- **arXiv API, OpenAlex and Semantic Scholar** are blocked by this workspace's network settings, so I couldn't run structured queries against them.
- **IEEE Xplore and Google Scholar** can't be queried directly from here.
- **ScienceDirect and Science.org** pages refused automated access.

---

## Closest items found, and why they don't match

| Paper | Link | What it does | Why it isn't our study |
|---|---|---|---|
| Rudge et al., *Memristor-based neural network accelerators for space applications: temporal averaging and SIRENs*, **Acta Astronautica 238 (2026) 656–667** | https://research.tudelft.nl/en/publications/memristor-based-neural-network-accelerators-for-space-application/ (arXiv 2509.04506) | The journal version of Map #6 paper 6. RRAM error falls from 0.07 to 0.01 on the G&C task, against 0.003–0.005 for state of the art | **The journal abstract still has no closed-loop flights, propagated trajectories or final-state error, and no MRAM/MTJ.** Cite the journal version from now on |
| Rudge et al., *Guidance and Control Neural Network Acceleration using Memristors* | https://arxiv.org/abs/2509.02369 | PCM and RRAM, open-loop cosine loss | Open-loop only; they say noise made closed-loop simulation hard |
| Rudge's other recent work (alphaXiv author page) | https://www.alphaxiv.org/@zacharia-a-rudge | Newest paper: *Improving On-board Shape Models Using Sun Sensors and Implicit Representations* (arXiv 2611.24976, Nov 2026) | A different topic; no closed-loop analog G&CNET follow-up is listed |
| Zhang, …, Xing, *Harnessing radiation-induced fluctuations in spintronic neuromorphic hardware for energy-efficient aerospace computing*, **Appl. Phys. Lett. 128, 064101 (2026)** | https://doi.org/10.1063/5.0303307 | A 4 Kb **SOT-MTJ crossbar** under heavy-ion irradiation (Bi ions). Radiation-induced conductance fluctuations become Hopfield weights for an 8-city travelling-salesman problem: 95.2% accuracy, 45 nJ, **only 1.04% TMR degradation** | **Not control, not G&CNET, not closed loop.** Useful two ways: (1) it's an aerospace + MTJ crossbar paper you must cite as related work; (2) the 1.04% TMR drop under heavy ions is more evidence that the MTJ cell is radiation-hard (feeds future-work F3) |
| *Continuous-time digital twin with analog memristive neural ODE solver*, Science Advances | https://www.science.org/doi/10.1126/sciadv.adr7571 (page would not load; title from search only) | From the title, analog memristors model a dynamical system | It appears to be about modelling dynamics, not controlling them. **Unverified**; check the abstract yourself |
| *A fully integrated analogue closed-loop in-memory computing accelerator based on SRAM*, Nature Electronics | https://www.nature.com/articles/s41928-025-01549-1 (page would not load) | From the title, "closed-loop" probably means an analog feedback circuit inside the chip | **Unverified**, but almost certainly not feedback control of a vehicle. It's a false positive for the term "closed-loop" |
| Chen, Liang et al., memristor reservoir robot control, Science Advances | DOI 10.1126/sciadv.adu2663 (already in gap-F-lock-in.md) | Real closed-loop control on analog hardware | Reservoir computing, not MTJ, not space. It remains the "analog closed-loop control is publishable" precedent |

---

## Still needed from you (about 30–45 minutes)

These searches reach paywalled venues I can't access. If any result is a **closed-loop G&CNET or control network on simulated analog or MTJ hardware**, send me the title and I'll re-plan.

1. **IEEE Xplore:** `("guidance and control" OR "G&CNET" OR spacecraft OR "flight control") AND ("in-memory computing" OR memristor OR MRAM OR crossbar)`
2. **IEEE Xplore:** `("magnetic tunnel junction" OR MRAM OR spintronic) AND ("controller" OR "control policy" OR "closed-loop")`
3. **Google Scholar:** `"closed-loop" "analog in-memory" neural network controller noise trajectory`
4. **Google Scholar:** `"Rudge" memristor guidance control` (sorted by date, to catch any 2026 follow-up)
5. **AIAA Aerospace Research Central** (arc.aiaa.org), *new, since aerospace venues such as AIAA SciTech publish this kind of work*: `neural network guidance memristor OR "in-memory" OR analog hardware`
6. **Google Scholar, "cited by" on Rudge 2509.02369 and on the Acta Astronautica paper.** This is the fastest check of all: anyone extending their work will cite them.

---

## Changes to the plan

- Cite the **Acta Astronautica 2026** version of Rudge et al. alongside the arXiv version.
- Add **Zhang et al., APL 2026** to related work (aerospace + MTJ crossbar + radiation). It also strengthens the "MTJ cell is radiation-hard" argument for future work.
- Nothing else in gap-F-study-plan.md changes.


---

## Round 2: IEEE Xplore and Google Scholar (11 Dec 2026, run in a cloud browser)

| Search | Results | Matches? |
|---|---|---|
| IEEE Xplore: `("guidance and control" OR spacecraft OR "flight control") AND ("in-memory computing" OR memristor OR MRAM OR crossbar)` | 24 | **None.** Closest: Deng, Wang & Deng, *Memristive Circuit of Quaternion Multiplication and Its Application in Aircraft Attitude Computation*, IEEE TCAS-II 71(8), 2024. That's analog arithmetic for attitude, not a neural controller. Also Korkian et al., *Single Event Upsets Under Proton, Thermal, and Fast Neutron Irradiation in Emerging Nonvolatile Memories*, IEEE Access 10, 2022 (commercial MRAM radiation data, useful for future work F3) |
| IEEE Xplore: `("magnetic tunnel junction" OR MRAM OR spintronic) AND ("neural network controller" OR "control policy" OR "closed-loop control")` | 2 | **None** (a spintronic gyroscope, 2026; an MTJ random-number generator, 2020) |
| Scholar "Cited by" on Rudge 2509.02369 | 2 | **None.** The citers are a review (Mystkowska et al., *Hardware platforms enabling edge AI for space applications*, IEEE Access 2025) and Rudge's own follow-up |
| Scholar "Cited by" on Rudge, Acta Astronautica | 5 | **None.** The citers are a cryogenic memristor model, the MasconCube gravity model, gamma-irradiated NbOx neurons, a memristor interface study, and a book chapter |
| Scholar: `"closed-loop" "in-memory computing" "neural network controller" OR "control policy" noise trajectory` (since 2020) | 19 | **None that match.** Adjacent work: Shili et al., MDPI *Electronics* 2025 (a PCM analog in-memory unit inside a motor thermal-protection loop; not a learned trajectory controller) and Yu et al., *Advanced Photonics Nexus* 2026 (photonic spiking reinforcement learning for robot control on noisy hardware). **Both are good related-work citations for "analog hardware inside a control loop"** |
| Scholar: `"magnetic tunnel junction" OR MRAM crossbar "neural network" "closed-loop control" OR spacecraft OR "guidance"` (since 2020) | ~612, top 10 read | **None.** The top three hits are exactly the papers already known (Zhang APL 2026 and both Rudge papers), which suggests the topic space really is this thin |

**Not run:** the AIAA Aerospace Research Central search. That's optional, since Scholar indexes most AIAA papers.

### Verdict after round 2: the lock-in holds

- No closed-loop analog G&CNET exists on IEEE Xplore or Google Scholar.
- Nothing runs a control network on MTJ hardware.
- Only two papers cite the ESA work, and neither adds closed-loop evaluation.

**New citations to add:**
- Shili et al. 2025 and Yu et al. 2026, as analog/noisy hardware inside a control loop.
- Korkian et al. 2022, for MRAM single-event upset data.
- Mystkowska et al. 2025, an edge-AI-for-space hardware review.
