---
title: "Closed-Loop Evaluation of Neural Spacecraft Guidance on Non-Ideal MTJ Crossbar Hardware"
author: "Subhadeep Das"
alias: "emtypyie"
affiliations:
  - "Independent Researcher, Kolkata, India"
author_note: "Undergraduate student: BS in Aeronautics and Space Technology, Indian Institute of Technology Madras, and B.Tech in Computer Science and Engineering (AI & ML), Techno India University. This work was done independently, without institutional supervision or funding."
email: "me@emtypyie.in"
website: "https://emtypyie.in"
orcid: "https://orcid.org/0009-0008-8412-6239"
date: "December 2026"
doi: "10.5281/zenodo.25371392"
---


## Abstract

Guidance and control networks (G&CNETs) are small neural networks that map a spacecraft's state to a thrust command. Earlier work proposed running them on analog in-memory computing hardware, but judged that hardware open-loop, by comparing each output with the optimal one. We fly the whole transfer instead. A G&CNET for a low-thrust transfer runs closed-loop while its weights sit in a simulated magnetic tunnel junction (MTJ) crossbar with bit-sliced binary cells, finite DAC and ADC resolution, cell-to-cell spread, read noise, temperature drift and directional write errors. Open-loop error does not predict where a single flight ends up (per-flight Spearman correlation between −0.02 and 0.14), even though it does rank whole hardware settings. An ideal 8-bit chip with a median open-loop error of 2 × 10⁻⁴ raises the median final miss from 101,000 km to 72 million km. For write errors, the number of flipped cells and their bit position matter, and the flip direction does not make chips worse; extra write protection on the top bit slices recovers much of the loss. To make an 8-bit chip fly, we combine a 10% time margin, training with the chip's rounding in the loop, and a one-time calibration of each chip against its measured cells. At 0.5% cell spread, calibrated chips deliver 95–100% of flights without read noise and 79–94% with 0.05% read noise per inference, depending on the training seed (30–32 chips per seed). With a 14-bit DAC and 12-bit ADC this becomes 91–98% and 71–87%. Calibrations stored every 5 °C keep 91–99% of flights within ±2.5 °C. The method has clear limits: one of three seeds is weaker, two chips were not rescued, and at 1% spread only 44% of flights arrive.

Index Terms: magnetic tunnel junction, in-memory computing, analog crossbar, neural guidance and control, low-thrust trajectory, closed-loop evaluation, write errors, calibration.

## I. Introduction

A guidance and control network (G&CNET) is trained to imitate optimal trajectories and then flies the spacecraft on its own. It takes the current state and returns a thrust direction [1], [2]. These networks are small, a few tens of thousands of weights, so they could fit on low-power analog in-memory computing (IMC) chips, where weights are stored as device conductances and a matrix-vector product happens in one analog read.

Rudge et al. simulated G&CNETs on phase-change (PCM) and resistive (RRAM) crossbars [3], [4]. They measured accuracy open-loop: one minus the cosine similarity between the network's thrust direction and the optimal one, averaged over a test set. In their discussion they say the noisy analog outputs made the spacecraft dynamics hard to integrate, so they did not fly the spacecraft with the analog network in the loop [3].

The G&CNET papers themselves judge a network by the final position and velocity error after a flight. Origer and Izzo showed that small per-step errors add up over a flight, and that refining the network on the closed-loop result removes much of that error [1]. A hardware study that only reports open-loop loss may therefore miss the error that matters for the mission.

We use magnetic tunnel junctions (MTJs) as the memory device. MTJs are non-volatile and fast and have high endurance, but each cell stores one bit, and the two resistance states are relatively close (tunnel magnetoresistance, TMR, of about 150% in commercial parts [5]). A multi-bit weight therefore has to be split across several cells (bit slicing). Writing a cell is a random process, and the error rate can differ a lot between the two switching directions [6], [7].

This paper looks at three questions:

1. Does open-loop accuracy predict closed-loop mission success when the network runs on an MTJ crossbar?
2. At the same mean write error rate, do directional (asymmetric) MTJ write errors hurt more than symmetric ones, and which cheap protection helps?
3. What does an 8-bit MTJ chip need (converter resolution, read noise, cell spread, calibration, temperature handling) for the spacecraft to actually arrive?

Our contributions are:

1. A closed-loop evaluation of a spacecraft G&CNET on a simulated MTJ crossbar, scored with the final-state metric used in the G&CNET literature. In our searches (Section II) we found no earlier closed-loop study of a guidance network on any analog IMC model.
2. Evidence that open-loop error is a weak proxy for mission success on this kind of hardware, at the level of single flights and of whole chips.
3. A write-error study that pairs every asymmetric chip with a symmetric chip that has the same number of flips. It shows that failure follows flip count and bit position rather than direction, and that protecting a small share of cells recovers much of the loss.
4. A working recipe for an 8-bit chip, tested on three training seeds and 16–32 simulated chips per setting: time margin, chip-aware training, per-chip calibration, read averaging, 13–14-bit DAC with 12-bit ADC, and calibration bands every 5 °C. We also report where it fails.

All results are from simulation. We wrote the code from the published equations and did not have the original authors' code or data.

## II. Background and Related Work

G&CNETs. Izzo and co-workers showed that a feed-forward network trained on optimal state-action pairs can serve as an onboard guidance and control policy [2]. For low-thrust transfers, Origer and Izzo train a $3 \times 128$ softplus network by behavioural cloning (BC) on optimal trajectories generated backwards from the target. They then refine it by back-propagating the final-state error through the whole flight, treating the closed loop as a neural ODE [1]. They report the final position and velocity error over 500 flights. These works use floating-point networks.

G&CNETs on analog hardware. Rudge et al. modelled the same kind of network on PCM and RRAM crossbars with DAC and ADC quantisation, read noise and stuck-at faults [3]. A later paper added temporal averaging and SIREN networks [4]. Both report open-loop test loss. Neither propagates a trajectory.

MTJ memory. An MTJ stores one bit in its parallel (P, low resistance) or antiparallel (AP, high resistance) state. Commercial parts need a TMR of about 150% or more [5], and TMR drops as temperature rises [8]. Spin-transfer-torque writes fail at random. Ray et al. report raw write error rates of about 0.003 for P→AP and 0.09 for AP→P at a 10 ns pulse [6], so the two directions differ by about 30 times. Imamura et al. show that the write error rate varies from cell to cell with a log-normal spread [7].

Gap. In December 2026 we searched the open web, IEEE Xplore and Google Scholar (including the papers that cite [3] and [4]) for closed-loop tests of neural controllers on memristive, MRAM or other analog in-memory hardware. The AIAA digital library was not searched. We did not find a study that flies a guidance network in closed loop on a model of analog IMC hardware.

## III. Problem Setup

### A. Transfer task

We use the time-optimal low-thrust transfer from [1]. The spacecraft starts in the asteroid belt and must reach a point on a circular orbit of radius 1.3 AU. The dynamics are written in a frame that rotates with that orbit, so the target is a fixed point at rest. The thrust acceleration is fixed at $\Gamma = 0.1\ \mathrm{mm/s^2}$, and the network only chooses its direction. The nominal start state is taken from [1, Table 1]. Fig. 1 shows three example flights.

![Fig. 1. Three closed-loop flights of an earlier refined network (solid) and the BC network (dashed) from the same start states, with the optimal trajectory dotted. Sun-centred rotating frame, z scaled by 4. Right: out-of-plane motion and distance to the target over time.](figures/fig7-trajectories-3d.png){width=100%}

Nominal transfer time. For this start state our solver finds a time-optimal transfer of 5.39 years, while [1] reports 4.62 years. We checked the constants, the dynamics and the start state, and the start state also matches the Kepler elements in an earlier paper from the same group [9]. A global scan over 200,000 final costates, followed by exact polishing, found only the 5.392-year solution, and a direct-method check agreed. A 4.62-year transfer would need $\Gamma \approx 0.11\ \mathrm{mm/s^2}$. We could not find the cause of the difference, so we keep 5.39 years. All our expert data comes from this solution, and our numbers should not be compared directly with those in [1].

Time margin. The time-optimal transfer thrusts at full power the whole way, which leaves no spare thrust for correcting errors. For the hardware experiments in Section VII we also use a version with margin: the spacecraft flies for $1.10\,T$, and the expert is time-optimal for an engine with 0.8829 of the real thrust, so the real spacecraft has about 12% thrust in reserve. Sections V and VI use the original task without margin, because they were run first. With 8-bit chip-aware networks on an ideal 8-bit chip, the margin raised arrivals from 4.0 ± 5.7% to 42.3 ± 9.7% over three seeds in a smaller-data test (Fig. 2), so we kept it for all hardware work.

![Fig. 2. Share of flights arriving with and without a 10% time margin, three training seeds, 8-bit chip-aware networks on an ideal 8-bit chip (smaller training set). Error bars: 95% Wilson intervals over 500 flights.](figures/p4-margin-seeds.png){width=60%}

### B. Expert data

Optimal trajectories follow from Pontryagin's principle, with thrust direction $\hat{\mathbf{t}}^{*} = -\boldsymbol{\lambda}_v / \lVert \boldsymbol{\lambda}_v \rVert$, where $\boldsymbol{\lambda}_v$ is the velocity costate. As in [1], we generate them backwards from the target. The target is an equilibrium point of the rotating-frame dynamics, so any final costate gives a valid optimal trajectory. We perturb the nominal final costate and integrate backwards with scipy's DOP853 (relative tolerance $10^{-10}$). The training set has 100,000 trajectories with 100 state-action samples each, plus 50 extra samples in the last 5% of each trajectory, near the target. Start states for all test flights come from a separate held-out set.

### C. Network and training

The network is a $3 \times 128$ softplus MLP with 6 standardised inputs (position and velocity in the rotating frame) and 3 outputs, normalised to a unit thrust direction. It has 34,307 parameters [1], [10]. Training follows [1] in three stages: behavioural cloning with the loss $\mathcal{L} = \langle 1 - \cos\theta \rangle$, where $\theta$ is the angle between the predicted and expert directions; neural-ODE refinement, in which the network flies with a differentiable RK4 integrator and the squared final-state error is back-propagated into the weights; and a short Adam polish at a smaller integration step.

On 500 held-out flights the median final miss is 1.55 million km after BC, 138,000 km after refinement and 134,500 km after polishing (95th percentile 354,000 km, median velocity error 13 m/s). From the single nominal start state the polished network misses by 24,000 km and 2.1 m/s. The largest gain came from the data: moving from 20,000 to 100,000 trajectories with extra end samples cut the median miss by a factor of 4.3.

### D. Closed-loop flight

Each flight starts from a held-out start state and runs for that trajectory's optimal time $T$, with RK4 at a step of 0.01 time units (0.58 days). The network is called every 2.9 days and its output is held in between (zero-order hold, ZOH), as an accelerator would run it. Reference [1] instead calls the network at every integrator stage. Our refined networks are tuned to ZOH and do worse with continuous control (1.06 million km against 586,000 km for an earlier refined network), so we always fly them with ZOH. Flying the exact optimal control with the same integrator reaches the target to within about 3 km, so integration error is negligible.

### E. Success rule

A flight arrives if its final position miss is below 300,000 km. A chip is scored by the percentage of its flights that arrive, with the median miss as a secondary statistic. Velocity error is reported but not used for pass or fail.

Why 300,000 km. We needed a line that the software network can actually meet, so that any loss on the chip shows up as a drop below the software rate. The float network meets 300,000 km on 89% of flights (95% CI 81–94%, 100 held-out starts) on the task without margin, and on 100% with the margin. A rule based on percentiles did not work. Our first idea was twice the float network's 95th percentile (710,000 km), but a 14-bit chip with no flaws at all already has a 95th percentile of 771,000 km, so every chip would have failed, including perfect ones. In absolute terms 300,000 km is 0.002 AU, about 0.8 times the Earth–Moon distance, at the end of a flight of more than five years. We see the network's job as bringing the spacecraft close enough for a separate terminal phase to take over. We did not find a published hand-off distance to cite, so this is our own choice. The rule was fixed before the calibration runs and was not changed afterwards.

The nominal gap. Our nominal transfer takes 5.39 years, while [1] reports 4.62 years for the same start state (Section III-A). We could not close this gap, so the absolute miss numbers here are not comparable with [1]. The comparisons inside this paper are still fair, because every network, chip and threshold uses the same 5.39-year solution and the same held-out starts.

Table I shows how the float network's arrival rate depends on the threshold.

| Threshold (km) | 300,000 | 200,000 | 150,000 | 100,000 |
|---|---|---|---|---|
| Float network, % arriving (100 starts) | 89 | 73 | 59 | 40 |

: TABLE I. Float network arrival rate at different thresholds.

## IV. MTJ Crossbar Model

We wrote our own PyTorch model of the crossbar so that each step is easy to inspect and change.

The 33,920 weights are stored in MTJ cells. The 387 biases and the input standardisation stay in digital registers. Each cell is binary, with conductance $G_\mathrm{P} = 1/R_\mathrm{P}$ or $G_\mathrm{AP} = 1/\big(R_\mathrm{P}(1 + \mathrm{TMR})\big)$, with $R_\mathrm{P} = 6\ \mathrm{k\Omega}$. A signed weight is quantised to $b$ bits with one scale per output column and stored as $b - 1$ magnitude slices on a positive and a negative column (differential encoding). At 14 bits this is about 882,000 cells.

Inputs pass through a DAC, which is signed for the first layer and unipolar for the hidden layers because softplus outputs are never negative. Rows are read 32 at a time, each column group goes to an ADC, and the slices are shifted and added digitally. DAC and ADC ranges are calibrated once on an ideal copy of the chip. Device spread is a log-normal variation of $R_\mathrm{P}$ and $R_\mathrm{AP}$ with relative standard deviation $\sigma$, drawn once per chip. Read noise is Gaussian noise on each cell current, drawn again at every read.

Write errors (Section VI) are applied to the stored cell states. The programming protocol decides which flip directions can occur: `reset_then_write` resets every cell and then writes, so only P→AP writes can fail, while `overwrite` writes in both directions. A direction ratio $r = p_{\mathrm{AP}\to\mathrm{P}} / p_{\mathrm{P}\to\mathrm{AP}}$ sets the asymmetry, and per-cell error rates have a log-normal spread [7]. The number of flips is matched exactly to the target mean rate on the actual weight map, so different arms have the same number of flips and differ only in where the flips fall and which way they go.

With no flaws, a chip with $b$-bit weights gives exactly the same outputs as $b$-bit rounding of the float weights in software, which we use as a self-test. The model leaves out DAC and ADC nonlinearity, IR drop and sneak paths, and the main runs do not include back-hopping.

Temperature is modelled by keeping $R_\mathrm{P}$ fixed and letting TMR fall linearly to 0.7 of its room value at 125 °C [8], [5]. The decoder uses the conductance step measured at calibration unless a temperature sensor is used to correct it.

How realistic is this? The structure follows real MTJ arrays: one bit per cell, bit slicing, differential column pairs, a limited number of rows per read, finite DAC and ADC, and per-read noise. The write errors use measured directional rates [6] and a measured log-normal spread [7], and the temperature trend comes from [8]. The flaw levels are a different matter. The levels at which our chips fly (0.5% cell spread, 0.05% read noise per inference) are much tighter than the defaults we took from the literature (5% spread, 1% read noise). We do not claim that today's MTJ arrays meet them. We report them as requirements. Two things make them less extreme than they look. Calibration only needs the spread to be fixed and measurable, not small. And read noise can be averaged, because guidance runs only every 2.9 days, so 1% noise averaged over 400 reads becomes 0.05%. Whether real cells can be measured to about 0.02%, and whether their noise really averages like independent noise, can only be checked on hardware.

## V. Open-Loop Accuracy and Closed-Loop Success

### A. Single flights

For each held-out start we compute the open-loop error along the expert trajectory, $\langle 1 - \cos\theta \rangle$, and the final miss when the network flies from that start. Table II gives the Spearman rank correlation between the two over 500 flights per network.

| Network | Spearman $\rho$ | $p$ |
|---|---|---|
| BC, continuous control | 0.11 | 0.015 |
| BC, ZOH | 0.14 | 0.002 |
| Refined | 0.004 | 0.93 |
| Refined, second stage | 0.02 | 0.66 |
| Final (100k trajectories, refined and polished) | −0.02 | 0.70 |

: TABLE II. Correlation between per-flight open-loop error and final miss (float networks, ZOH unless stated).

The BC network shows a weak positive correlation. After refinement there is none. Fig. 3 shows the refined network: the flights with the lowest open-loop error spread over the same range of final miss as the rest.

![Fig. 3. Open-loop loss against final miss for 500 flights of the refined network in ZOH ($\rho = 0.004$).](figures/fig4-openloop-vs-closedloop.png){width=70%}

### B. Whole chips

The difference is larger for chips. On an ideal 8-bit chip (8-bit weights, no spread or noise, ideal converters), the earlier refined network has an open-loop error of $5.4\times 10^{-4}$ relative to its float version, yet its median miss rises from 644,000 km to 17 million km, 26 times worse. For the final network the median per-sample open-loop error on the same chip is $2.0\times 10^{-4}$, and the median miss rises from 101,000 km to 72 million km. Rounding the float weights to 8 bits in software gives the same numbers, so the effect does not come from the crossbar code. We also see chips with similar open-loop error whose median miss differs by a factor of ten (12 million and 130 million km at 1% device spread, a small number of chips).

### C. Weight precision

Fig. 4 shows the final network on an ideal chip at three weight widths. The median miss is 72 million km at 8 bits, 5.6 million km at 12 bits and 543,000 km at 14 bits. Random multiplicative noise of 0.1% on the float weights already pushes the median miss to about 5 million km. A 14-bit chip with no device flaws gets 11% of flights under 300,000 km (95% CI 6–19%), against 89% for the float network. Weight rounding alone sets this limit before any MTJ flaw is added.

![Fig. 4. Median final miss of the final network on an ideal chip against weight width. Dashed: float network. Dotted: 300,000 km success threshold.](figures/p1-weight-bits.png){width=60%}

We think refinement settles on a solution that depends on very fine weight detail. The open-loop loss looks at one control step at a time, while the final miss adds up small direction errors over about 680 control steps. This is our interpretation and we have not tested it beyond the precision sweep. One related observation: the final network passes within a median of 25,600 km of the target before drifting away to its final miss, so most of the miss builds up near the end.

Open-loop error is not useless, though. Across hardware settings (240 chip rows on the margin network that vary ADC bits, DAC bits, rows per read and read noise), the Spearman correlation between a chip's mean open-loop error and its median miss is 0.89 ($p < 10^{-80}$). So open-loop error can tell a bad setting from a better one. What it cannot do is say whether a given chip or a given flight will arrive. In Section V-B, a 26-fold and a 700-fold rise in miss came with open-loop errors that still looked small.

For control tasks, open-loop error on its own would have rated the 8-bit chip above as nearly lossless. We think hardware for control should be evaluated by flying it.

## VI. Write Errors

### A. Setup

To isolate write errors we use a 14-bit chip with ideal converters and no device spread or read noise, so write errors are the only flaw added to 14-bit rounding. The network is the final network on the task without margin. For each setting we program 100 random chips and fly the same 100 held-out starts on each. Each asymmetric chip has a symmetric twin with the same seed and the same number of flips.

Write error rates (after write-verify) are $10^{-7}$, $10^{-6}$, $10^{-5}$ and $10^{-4}$. We lowered the range from the original plan because at $10^{-3}$ every chip fails from flips in the most significant slices. By our own arithmetic, one write-verify retry turns the raw rates in [6] (0.003 and 0.09) into about $9\times 10^{-6}$ and $8\times 10^{-3}$, which lowers both rates and raises their ratio from about 30 to about 900.

The arms are `reset_then_write` (only P→AP errors), `overwrite` with ratio 1 (a symmetric control) and `overwrite` with ratio 30 (the direction reported in [6]). The direction sweep has 2,404 chips and 240,000 flights. No flight diverged.

### B. Direction

Under the frozen rule, no asymmetric arm did worse than its symmetric twins (Table III). The only clear difference goes the other way: at $10^{-5}$, `overwrite` with ratio 30 delivered 12.9% of flights against 5.0% for its twins (paired difference +7.9 points, 95% CI 2.0 to 14.0, Wilcoxon signed-rank $p = 0.01$). The earlier chip-level analysis gives the same picture. Counting a chip as failed when its median miss exceeds 710,000 km, the asymmetric arms failed 13–18% of chips at $10^{-6}$ against 12% for the twins (Fisher exact $p = 0.32$–$1.0$), and at $10^{-5}$ the ratio-30 arm failed 67% against 80% ($p = 0.054$). We made twelve such comparisons without correcting for multiple tests, and none reaches $p < 0.05$. An early look at 20 chips had suggested that directional errors fail about twice as often. The 100-chip runs do not support that, and we do not claim it.

| Protocol | WER | Asymmetric, % arriving | Symmetric twin, % arriving | Paired difference (95% CI) | $p$ |
|---|---|---|---|---|---|
| overwrite, ratio 1 | $10^{-6}$ | 14.3 | 13.2 | +1.1 (−3.3, 5.6) | 1.00 |
| overwrite, ratio 30 | $10^{-6}$ | 12.4 | 13.2 | −0.8 (−4.7, 3.0) | 0.36 |
| `reset_then_write` | $10^{-6}$ | 13.0 | 13.2 | −0.2 (−4.0, 3.8) | 0.77 |
| overwrite, ratio 1 | $10^{-5}$ | 6.7 | 5.0 | +1.7 (−3.1, 6.5) | 0.59 |
| overwrite, ratio 30 | $10^{-5}$ | 12.9 | 5.0 | +7.9 (2.0, 14.0) | 0.01 |
| `reset_then_write` | $10^{-5}$ | 8.3 | 5.0 | +3.3 (−1.1, 7.9) | 0.12 |

: TABLE III. Mean share of flights arriving per chip, asymmetric chips against their symmetric twins (100 pairs each, 100 flights per chip, 300,000 km rule). p from the Wilcoxon signed-rank test.

### C. Flip count and bit position

What separates good chips from bad ones is the number of flips. Fig. 5 groups the 600 asymmetric chips at $10^{-6}$ and $10^{-5}$ by their number of flipped cells. No chip without flips lost all its flights (0 of 98, 95% CI 0–4%). With one to three flips, 23% of chips (18–30%) had no arriving flights, and with seven or more flips 75% (70–80%) had none. The Spearman correlation between flip count and a chip's arrival rate is −0.48 (600 chips, $p < 10^{-30}$). The cause is bit slicing. A flip in magnitude slice $k$ changes the weight by $2^{k}$ steps, so at 14 bits one flip in the top slice is an error of 4,096 steps, larger than most weights.

![Fig. 5. Share of chips with no arriving flights, grouped by the number of flipped cells (asymmetric chips at WER $10^{-6}$ and $10^{-5}$, all three protocols). Error bars: 95% Wilson intervals.](figures/p2-flips-vs-arrival.png){width=60%}

Something we cannot explain yet: chips with one to three flips also have a higher mean arrival rate (14.3%, 95% CI 11.9–16.9%) than the flip-free chip (11%). A few small flips seem to help some chips while a badly placed one ruins others. One guess is that flips in low slices act like dither on the 14-bit rounding. This needs a dedicated test before we can say more.

### D. Protecting the top slices

Since flips in the top slices do the damage, we tested giving only those slices extra write effort, such as an additional write-verify or a redundant copy. In the model, the error rate on the $k$ most significant magnitude slices is multiplied by a protection factor (0 for perfect protection, 0.1 for one realistic extra verify). The total number of flips is kept the same, so flips move to lower slices instead of disappearing. This tests placement only and is a conservative estimate of what protection can do. Protecting $k$ slices costs $k/13$ of the cells at 14 bits: 7.7% for $k = 1$, 15.4% for $k = 2$ and 23.1% for $k = 3$.

| Protocol | $k = 0$ | $k = 1$ | $k = 2$ | $k = 3$ | $k = 2$, factor 0.1 |
|---|---|---|---|---|---|
| overwrite, ratio 1 | 6.7 (3.4–10.3) | 15.4 (10.4–21.0) | 16.7 (11.8–22.0) | 22.0 (16.7–27.6) | 15.4 (10.5–20.7) |
| overwrite, ratio 30 | 12.9 (8.3–17.8) | 18.4 (12.9–24.2) | 20.3 (14.6–26.3) | 26.8 (20.7–33.3) | 18.0 (12.5–23.9) |
| `reset_then_write` | 8.3 (4.5–12.6) | 12.4 (7.8–17.5) | 18.0 (12.7–23.7) | 21.0 (15.5–27.0) | 16.7 (11.5–22.3) |

: TABLE IV. Mean % of flights arriving per chip at WER $10^{-5}$ with the top $k$ slices protected (asymmetric chips, 100 per cell, bootstrap 95% CI).

Protection helps under all three protocols (Table IV, Fig. 6). Against $k = 0$ on the same chips, every protected setting is better at $p \le 0.014$ (Wilcoxon signed-rank), except $k = 1$ with `reset_then_write` ($p = 0.07$). For `overwrite` with ratio 1, the median chip miss falls from 3.27 million km at $k = 0$ to 1.69, 0.85 and 0.55 million km at $k = 1$, 2 and 3. A single extra verify on the top two slices (factor 0.1) gets 0.99 million km, against 0.85 million km for perfect protection, so a perfect verify adds little. At $10^{-6}$ the median chip does not change, but the share of chips whose miss is more than three times the flip-free chip's falls from 10% to 0%. Symmetric twins improve in the same way (mean miss 15.7 to 2.16 million km at $10^{-5}$), so the effect depends on slice position and not on flip direction.

![Fig. 6. Mean share of flights arriving per chip at WER $10^{-5}$ against the number of protected top slices, for three write protocols. Error bars: bootstrap 95% CI over 100 chips. Dashed: flip-free 14-bit chip.](figures/p3-top-slice-protection.png){width=60%}

With $k = 3$ the protected chips arrive more often than the flip-free chip (22.0%, CI 16.7–27.6%, against 11%). This is probably the same effect as the one in Section VI-C, and we do not claim it as a result yet.

For a closed-loop controller, then, the useful number is the chance of a flip in the top few slices, more than the mean error rate or its direction. Extra write-verify on 8–15% of the cells is a low-cost way to reduce it. A small pilot on the 8-bit margin network (10 chips, overwrite at ratio 30) points the same way: at $10^{-5}$ only 4–6 cells flip per chip, yet arrivals fall to 65%, and protecting the top slice brings them back to 84%. Ten chips is too few to quote as a result.

## VII. Making an 8-bit Chip Fly

Sections V and VI show what goes wrong. This section asks what it takes to make a chip work. All results here use the time-margin task (Section III-A) and 8-bit weights, which is about 477,000 cells (Fig. 7).

![Fig. 7. The guidance chip we simulate, at block level: four crossbar tiles with differential bit-sliced MTJ cells, 14-bit DACs and 12-bit ADCs, a digital controller for scaling, read averaging, softplus and a per-layer gain from a temperature sensor, and the ground calibration loop.](figures/system-diagram.png){width=100%}

### A. Network for the margin task

The margin network has the same body as before, with a fourth output for the throttle. The throttle starts at the expert's value, and refinement can learn to use the spare thrust. In float, it reaches a median miss of 6,117 km, and all 500 held-out flights arrive. We then refine it with the chip's 8-bit rounding inside the flight ("chip-aware" training, with a straight-through gradient for the rounding). On an ideal 8-bit chip, the chip-aware network delivers 100% of flights (median 136,800 km). To see how much the outcome depends on training luck, we trained three seeds of this network. They share the same warm start but differ in data split, shuffling and refinement batches.

### B. Uncalibrated chips

Cell-to-cell spread is the main problem. With no calibration and ideal converters, the share of arriving flights drops to 80% at 0.01% spread, 65% at 0.02% and 1.7% at 0.05%. At 0.1% and above it is 0% on every chip (10 chips per level). At 0.5% spread almost every chip fails: averaged over seeds, uncalibrated chips deliver 0–2% of flights. Our default spread taken from the literature is 5%, which is far beyond this limit. Training with a newly drawn random spread on every flight did not help (13–43 million km, 0% arriving).

### C. Per-chip calibration

The fix is to treat each chip's spread as a fixed error that can be measured. On the ground, we read every cell once, fine-tune the network for 300 steps against that chip's measured weights, and program the result back to the same chip. We then fly 100 fresh held-out starts on each chip. Table V gives the results at 0.5% spread with ideal converters.

| Seed | no read noise | 0.025% read noise | 0.05% read noise |
|---|---|---|---|
| 0 | 95.3 (90.3–98.9), 30 chips | 91.5 (83.9–96.8), 18 | 78.7 (74.1–83.0), 22 |
| 1 | 100.0 (99.9–100), 32 | 99.4 (98.6–99.9), 28 | 94.1 (91.6–96.4), 32 |
| 2 | 96.8 (90.6–100), 32 | 96.3 (90.3–99.7), 32 | 90.8 (84.8–95.3), 32 |

: TABLE V. Mean % of flights arriving per chip after calibration at 0.5% spread (bootstrap 95% CI over chips). Read noise is per cell current, per inference.

Calibration brings almost every chip from about 0% to above 95% when there is no read noise. Read noise stays after calibration, because it changes on every read. At 0.05% per inference, the seeds come out at 79%, 94% and 91%. The seed effect is real. On the same six chips (20–25), seed 0 reaches 81% at 0.05% noise, against 96–97% for seeds 1 and 2 (Fig. 8). Measuring the cells with 0.02% error instead of perfectly costs about one point (3 chips).

![Fig. 8. The three training seeds on the same simulator. Each dot is one chip (100 flights); black marks the mean with a 95% bootstrap CI. (A) Calibration at 0.5% spread against read noise. (B) DAC 14 / ADC 12 after calibration. (C) Calibrated at 50 °C and flown at 47.5, 50 and 52.5 °C. (D) The same six chips at 0.05% read noise for each seed.](figures/seed-comparison.png){width=100%}

### D. Converters

Finite converters cost more than we expected. With a 14-bit DAC and a 12-bit ADC after calibration, the arrival rate is 90.8% (88.4–93.2, 20 chips), 97.7% (95.4–99.4, 20) and 95.4% (93.0–97.4, 22) for seeds 0, 1 and 2 without read noise. With 0.05% read noise it is 71.3% (67.6–75.2, 16), 87.0% (81.5–91.6, 20) and 74.8% (67.1–82.0, 22). On four seed-1 chips we varied one converter at a time (no noise / 0.05% noise): DAC 13 + ADC 12 gives 93.8 / 85.8%, DAC 12 + ADC 12 gives 79.0 / 66.8%, and DAC 14 + ADC 10 gives 67.7 / 51.3%. On seed 0, a 10-bit DAC left only 9% of flights. So the ADC needs 12 bits, and the DAC needs at least 13. These are small samples (4 chips) and should be read as a direction, not a final map.

### E. Read averaging

Guidance runs once every 2.9 days, so the chip has plenty of time to read each layer several times and average. On two seed-1 chips, 0.1% read noise gives 86.5%, 97.5% and 99.5% with 1, 4 and 16 averaged reads. At 0.2% noise the same counts give 50.5%, 81% and 98%. Averaging $N$ reads divides the noise by $\sqrt{N}$, so a cell with 0.2% noise read 16 times behaves like one with 0.05%. Two chips are not enough for a firm number, but the trend matches what we expect from $\sqrt{N}$.

### F. Temperature

TMR falls as the chip warms, so a chip calibrated at one temperature drifts at another. Calibrated at 25 °C, a chip that is 5 °C warmer delivers 0% of flights. A temperature sensor plus one digital gain per layer helps only a little, because each cell drifts slightly differently. What works is storing one calibration per temperature band and switching by sensor. Table VI uses a band centred at 50 °C with 0.025% read noise. Without the gain correction, ±2.5 °C gives 0% on every chip.

| Seed | 47.5 °C | 50 °C | 52.5 °C |
|---|---|---|---|
| 0 (20 chips) | 91.1 (86.8–95.0) | 95.3 (93.2–97.3) | 95.3 (92.0–97.8) |
| 1 (16 chips) | 94.5 (88.5–98.6) | 98.6 (96.9–99.7) | 90.8 (82.8–97.3) |
| 2 (16 chips) | 90.8 (80.1–98.3) | 96.3 (91.3–99.3) | 96.1 (91.1–99.8) |

: TABLE VI. Mean % of flights arriving per chip, calibrated at 50 °C and flown at 50 ± 2.5 °C with the sensor and per-layer gain correction (0.025% read noise, bootstrap 95% CI).

The hot end is harder. In a band centred at 100 °C with 0.01% read noise (seed 0, 10 chips), the mean is 73.3% at 100 °C (CI 48.8–94.3). Seven chips reach 85–100%, chip 70 reaches 48%, and chips 65 and 67 reach 9% and 0%. With 0.025% read noise instead, half of a smaller set of chips failed. So hot operation needs more averaging or a heater, and even then it depends on the chip.

### G. Limits of the method

- The training seed matters. Seed 0 is clearly weaker than seeds 1 and 2 once read noise or finite converters are added. With three seeds we cannot tell which outcome is typical, so we report all three.
- Calibration does not always work. Seed-2 chip 32 stayed at 0% after calibration without noise (23% at 0.05% noise), and seed-0 chip 14 reached only 37%. We have not yet found out why.
- 1% spread is too much. After calibration, 16 chips at 1% spread delivered 44.0% of flights on average (CI 23.1–65.5). Only 4 of 16 chips reached 95%, and several stayed at 0%.
- Losses add up. Seed 0 with a 14-bit DAC and 0.05% read noise is at 71%.
- The converter map and the read-averaging results come from 4 and 2 chips.

Putting these together, a chip that flew reliably in our simulation needs a 10% time margin in the task, chip-aware 8-bit training, top-slice write-verify, one calibration per chip (and per 5 °C band) against cells measured to about 0.02%, read noise of 0.05% or less per inference (or averaging that gets there), a DAC of 13–14 bits, a 12-bit ADC, and a cell-to-cell spread of 0.5% or less.

## VIII. Recommended Design

This section puts the results of Sections V–VII together as one chip specification. Every line in Table VII is a requirement we found in simulation, with the place in this paper where the evidence is. None of it has been built or measured.

| Part | Recommended value | Evidence |
|---|---|---|
| Task | Fly $1.10\,T$, with the expert solved for 0.8829 of the real thrust | III-A, Fig. 2: 4.0 ± 5.7% to 42.3 ± 9.7% arriving on an ideal 8-bit chip |
| Training | Behavioural cloning, neural-ODE refinement, then refinement with the chip's 8-bit rounding in the loop | VII-A: 100% arriving on an ideal 8-bit chip (median 136,800 km) |
| Weights | 8 bits, one digital scale per output column, differential pair, 7 magnitude slices; 476,672 cells | IV, VII |
| Cell | Binary MTJ, $R_\mathrm{P} = 6\ \mathrm{k\Omega}$, TMR 150% at room temperature ($R_\mathrm{AP} = 15\ \mathrm{k\Omega}$) | IV, [5] |
| Cell spread | 0.5% or less, fixed in time and measurable | VII-B, VII-G: 0–2% arriving without calibration; 44% after calibration at 1% |
| Calibration | Once per chip on the ground: read all cells (to about 0.02%), fine-tune for 300 steps, re-program | VII-C, Table V: 95–100% arriving without read noise |
| Read noise | 0.05% or less per inference after averaging; for example 0.2% per read with 16 reads averaged | VII-C, VII-E: 79–94% at 0.05%; 98% with 16 reads at 0.2% (2 chips) |
| DAC | 14 bits, 13 at the least | VII-D: 13 bits 93.8%, 12 bits 79.0% (4 chips, no noise) |
| ADC | 12 bits, 32 rows per conversion | VII-D: 10 bits drops to 67.7% (4 chips) |
| Writes | Extra write-verify on the top magnitude slice | VI-D: top-slice protection recovers most of the loss; 8-bit pilot 65% to 84% (10 chips) |
| Temperature | Sensor plus one digital gain per layer, and one stored calibration per 5 °C band; or a heater that holds the chip within ±2.5 °C of its calibration point | VII-F, Table VI: 91–99% within ±2.5 °C; 0% without the gain correction |
| Digital side | Biases, input standardisation, per-column scales, softplus, read averaging and band switching in a small controller | IV, Fig. 7 |

: TABLE VII. Recommended guidance chip and the evidence for each line.

Energy and why MTJ. We estimated the energy of one guidance step from the converter counts. One inference needs 390 DAC conversions and 8,176 ADC conversions per read. With 100–400 averaged reads and a 12-bit ADC at 0.1–1 pJ per conversion step (in the range of published designs [12]), one step costs about 0.3–13 mJ. The same network on a general-purpose processor needs 34,048 multiply-accumulates, or about 2–10 µJ at the instruction energies in [11]. So with read averaging the analog chip uses more energy per step, not less. Both are negligible here: guidance runs once every 2.9 days, so even 13 mJ is about 50 nW on average, and the whole flight has about 740 guidance steps. The argument for MTJ in this application is therefore not energy. It is that the weights stay stored with the power off between steps, and that MTJ cells are reported to tolerate radiation well, while the CMOS periphery is the weaker part. The recipe adds periphery (a 14-bit DAC and a temperature sensor), and this is a real trade-off. Switching temperature bands also means re-writing the cells, which brings back write errors and wear. Storing about twelve band calibrations as 8-bit digital weights takes about 400 kB. Holding the chip at one temperature with a heater avoids the switching altogether.

### A. The cell map of one chip

To show what the stored network looks like at the device level, we wrote the seed-0 chip-aware 8-bit margin network out as one resistance value per cell, for two chips. Each has 476,672 cells in four tiles ($6 \times 128$, $128 \times 128$, $128 \times 128$ and $128 \times 4$, with 7 slices × 2 cells per weight). A layer reads its weights back as

$$y_j = s_j \sum_i x_i \sum_k 2^{k}\,\frac{G^{+}_{ijk} - G^{-}_{ijk}}{\Delta G} + b_j,$$

where $G = 1/R$, $\Delta G = 1/R_\mathrm{P} - 1/R_\mathrm{AP}$, $s_j$ is the column scale and $b_j$ the digital bias. Rebuilding every layer's output from the saved resistances alone matches the simulator to within $5.3\times 10^{-7}$ (relative) on both chips.

The ideal chip has every cell at exactly 6,000 Ω or 15,000 Ω and delivers 100% of 100 held-out flights (median miss 135,387 km). The second chip has 0.5% log-normal spread. Its parallel cells range from 5,883 to 6,150 Ω (standard deviation 30 Ω) and its antiparallel cells from 14,663 to 15,349 Ω (standard deviation 75 Ω). After calibration it delivers 100% of flights (median 51,013 km), and 96% with 0.05% read noise (median 100,039 km). Calibration changed the state of 1,225 cells, which belong to 490 of the 34,048 weights. So the calibration that rescues a chip is a small edit: about 0.26% of the cells. The smaller median miss of the calibrated chip comes from the 300 fine-tuning steps on that chip, not from the spread. The full map is part of the released data.

### B. What is left for hardware

The table is a target, not a design. The next step is to check its two hardest lines on real devices: whether MTJ cell resistances can be measured to about 0.02% and stay put after programming, and whether read noise averages down as $\sqrt{N}$ on a real array. After that, a small crossbar tile with a 14-bit DAC and 12-bit ADC running one layer of the network would show whether the converter results hold. Radiation testing of the full chip, periphery included, comes last.

## IX. Limitations

This is a simulation study, and no hardware was built. The converter model is ideal apart from resolution: no nonlinearity, IR drop or sneak paths, and the main runs have no back-hopping. We studied one task, the transfer to the 1.3 AU orbit, and not the landing task in [1]. Our nominal transfer time differs from [1] (Section III-E). We fly with a 2.9-day hold, and the refined networks are tuned to it. Sections V and VI use the task without margin, while Section VII uses the margin task, so the two parts are not directly comparable. The flaw levels at which chips fly are requirements from simulation, not measured properties of real devices (Section IV). Three training seeds gave clearly different results, and three is still a small number. Some results in Section VII rest on 2 to 10 chips. We make no radiation claims. Published tests suggest that the MTJ cell is very hard and the CMOS periphery is the weaker part. An upset in a stored cell would look to the network like a write error, so Section VI gives only a first hint of that damage.

## X. Conclusion

We flew a spacecraft guidance network on a simulated MTJ crossbar and found that open-loop accuracy is a poor guide to whether the spacecraft arrives. A chip that is almost exact step by step can leave the spacecraft tens of millions of kilometres from the target, and per-flight open-loop error says almost nothing about which flights will miss. For write errors, flip direction did not make chips worse. What mattered was whether any flip landed in the top bit slices. An 8-bit chip can be made to fly in simulation, but only with several fixes together: a time margin, chip-aware training, a calibration per chip and per 5 °C band, enough read averaging, a 13–14-bit DAC with a 12-bit ADC, and cell spread of 0.5% or less. Table VII collects these into one chip specification with the evidence for each line. Even then, the outcome depends on the training seed and on the chip. The next steps are a fourth seed, a look at the two chips that calibration did not rescue, and in the long run a test on real MTJ hardware.

## Acknowledgement

The author did this work independently, outside any course or funded project, without supervision and without institutional or external funding.

## Code and Data Availability

The simulator, training and evaluation scripts, trained network checkpoints, per-chip result tables, run logs and the resistance map of Section VIII-A are available at https://github.com/emtypyie/mtj-gcnet. Expert data files larger than 100 MB are provided separately and can also be regenerated with the included scripts. The statistics and figures in this paper are produced by `code/scripts/30_paper_stats.py` from the result tables.

## References

[1] S. Origer and D. Izzo, "Closing the gap: Optimizing guidance and control networks through neural ODEs," arXiv:2404.16908, 2024.

[2] D. Izzo, E. Blazquez, R. Ferede, S. Origer, C. De Wagter, and G. C. H. E. de Croon, "Optimality principles in spacecraft neural guidance and control," Science Robotics, vol. 9, no. 91, eadi6421, 2024, doi:10.1126/scirobotics.adi6421; arXiv:2305.13078.

[3] Z. A. Rudge, D. Izzo, M. Fieback, A. Gebregiorgis, S. Hamdioui, and D. Dold, "Guidance and control neural network acceleration using memristors," arXiv:2509.02369.

[4] Z. A. Rudge, D. Dold, M. Fieback, D. Izzo, and S. Hamdioui, "Memristor-based neural network accelerators for space applications: Enhancing performance with temporal averaging and SIRENs," Acta Astronautica, vol. 238, pp. 656–667, 2026; arXiv:2509.04506.

[5] L. Wu, M. Taouil, S. Rao, E. J. Marinissen, and S. Hamdioui, "A survey on STT-MRAM testing: Failure mechanisms, fault models, and tests," arXiv:2001.05463, 2020.

[6] K. Ray, J. Vigier, S. Martin, C. Bouard, N. Lefoulon, M. Drouard, and G. Gaudin, "Pulse shaping to mitigate the impact of device imperfections in field-free switching using combined spin-orbit and spin-transfer torques," arXiv:2604.22574.

[7] H. Imamura, H. Arai, and R. Matsumoto, "Distribution of write error rate of STT-MRAM caused by a distribution of junction parameters," arXiv:2209.13828, 2022.

[8] R. Chen, A. Lee, Y. Hu, and X. Kou, "A read margin enhancement circuit with dynamic bias optimization for MRAM," arXiv:2309.09797, 2023.

[9] D. Izzo and S. Origer, "Neural representation of a time optimal, constant acceleration rendezvous," Acta Astronautica, vol. 204, pp. 510-517, 2023, doi:10.1016/j.actaastro.2022.08.045; arXiv:2203.15490.

[10] S. Origer and D. Izzo, "Guidance and control networks with periodic activation functions," arXiv:2405.18084, 2024.

[11] M. Horowitz, "Computing's energy problem (and what we can do about it)," in Proc. IEEE Int. Solid-State Circuits Conf. (ISSCC), 2014, pp. 10–14, doi:10.1109/ISSCC.2014.6757323.

[12] B. Murmann, "ADC performance survey." [Online]. Available: https://github.com/bmurmann/ADC-survey
