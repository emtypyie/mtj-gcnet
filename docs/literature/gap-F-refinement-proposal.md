# Gap F: proposal to add a closed-loop refinement stage (approved)

Status: **APPROVED by mema on 11 Dec 2026 (option A, Neural-ODE refinement).** Implemented as `code/gcnet/refine.py` and `code/scripts/05_refine.py`; see `docs/gap-F-reference.md` §4.1.

## 1. Why: what the paper actually does (checked against the PDF)

Source: Origer & Izzo, "Closing the Gap: Optimizing Guidance and Control Networks through Neural ODEs", https://arxiv.org/abs/2404.16908 (PDF read on 11 Dec 2026).

- **Two stages.** The network is first trained by behavioural cloning (BC) on expert data. It is then fine-tuned *through the flight dynamics*. The loss is the squared final-state error at the optimal time of flight t*, L = (x_target − x(t*))², and gradients come from the ODE sensitivities (Neural ODE). Integration uses heyoka (Taylor integrator) at about 1e-16 tolerance. The training and validation sets have 500 trajectories each.
- **Single nominal trajectory, transfer task:**
  - BC only: 1,241,662 km and 9e-2 km/s.
  - After refinement: 2,991 km and 5e-4 km/s (about 99% lower).
- **Batch of 500, transfer task:** refinement cuts the mean final position and velocity errors by about 70%. DAgger cuts them by only 14% (position) and 28% (velocity). The absolute batch means appear only in their Fig. 7, not in the text.
- **Their verdict on DAgger:**
  - It needs constant expert queries (new two-point boundary-value problem solves). It can pull in sub-optimal local minima, converges slowly, and needs tuning to avoid catastrophic forgetting.
  - Its plus side is that it scales well to large networks.
- **Their verdict on Neural ODE:** it learns directly from the dynamics, and no forgetting was seen. Its cost grows with network size, but our 34k-parameter network is small.
- **Not stated in the paper:** batch size, iteration count, learning rate value, run time and hardware. We will have to choose these ourselves.

**Conclusion.** The finding from the first laptop run is correct. Raw BC is known to fly poorly in closed loop. Our 33 million km median (CPU, 60 epochs) is probably mostly "BC ceiling" plus under-training, not a bug. Study-plan milestone M1 ("ideal network flies the transfer") realistically needs this second stage.

A diagnostic checklist is still worth running first:
- 500 epochs;
- trajectory plots;
- whether the flown states leave the δ bundles.

It tells us how much of the 33M km is under-training versus the BC ceiling.

## 2. Options

| | A. Neural-ODE refinement (recommended) | B. DAgger | C. Keep BC only |
|---|---|---|---|
| What | Backprop the final-state error through our batched PyTorch RK4 flights (ZOH mode) | Fly the network, query the expert at the visited states, add them to the data, retrain | Freeze the BC network as the ideal baseline |
| Paper result (500-trajectory batch) | −70% pos and vel error | −14% pos, −28% vel | baseline |
| Extra code | about 150 lines; reuses `closed_loop.py` and needs no new dependency | needs a robust per-state optimal-control solver (our shooting solver takes seconds per state and needs multistart) | none |
| Risk | memory if the control step is small; gradient blow-up over ~5 yr flights (use gradient clipping) | sub-optimal expert labels, slow, fragile | ideal miss of millions of km makes RQ2 tolerances meaningless |

We would not use heyoka. Plain backprop through our own RK4 is enough. torchdiffeq's adjoint method is a fallback if memory becomes tight.

## 3. Cost on mema's RTX 4050 laptop (estimate, not measured)

- **Flight length.** One flight is about 34 time units. In ZOH mode with control_dt = 0.05, that is about 680 network calls per flight. The RK4 substeps touch only the dynamics.
- **Memory.** For a batch of 500 flights, keeping all activations costs about 1 GB. That fits in the 4050's 6 GB.
- **Time.** A forward pass of 500 flights took 2.1 s on 4 CPU cores. Forward plus backward is roughly 3–4× that. The GPU helps less than usual here, because the steps are sequential and small. Expect about 3–8 s per iteration.
- **Total.** A few hundred to 1,000 iterations, so **about 1–2 hours** per refinement run. Real timings will be measured and logged.
- **DAgger** would be far slower. Every new state needs an expert solve (seconds each, with a risk of failure). Thousands of states per round means hours per round on 8 cores.

## 4. Schedule impact

- It adds **about 1 week** to weeks 3–5 (build, tune, validate).
- M1 moves from end of week 4 to end of week 5. The MTJ layer (week 6) starts about a week later, and the 14-week plan becomes about 15 weeks.
- The baseline thread can absorb this by running the refinement on the laptop while the MTJ layer code is written in parallel.

## 5. How it interacts with the research questions

- **RQ1 gets stronger, not weaker.** BC net and refined net form a natural pair:
  - The refined net may have a *similar or worse* open-loop cosine loss but a much smaller closed-loop miss.
  - That is a clean, flaw-free example of open-loop loss failing to predict closed-loop outcome.
  - We then repeat the comparison under MTJ flaws.
- **Which network gets the flaws?**
  - The main sweeps (RQ2–RQ4) use the **refined** network, because that is the one a mission would deploy.
  - The BC network is kept as a second arm in RQ1 and RQ2, so we can show whether closed-loop refinement also changes flaw sensitivity. A trajectory-optimised network might be more fragile; that is an open question, and we will not assume an answer.
- **Tolerances (week 4)** are set from the refined ideal network's miss distribution, not BC's.
- **RQ5 link.**
  - RQ5 (CMA-ES on biases and trims, scored by flights) is a gradient-free cousin of this stage.
  - The refinement code also gives us a *gradient-based* "flight-aware recalibration" for free: run the same loss with the MTJ model in the loop. This could be a comparison arm in RQ5.
  - That is only an option. It is not a new locked hypothesis, and it is mema's call.

## 6. If approved, the plan

1. Run the diagnostics first: 500-epoch BC, plots, bundle-departure check.
2. Add `gcnet/refine.py` (differentiable ZOH flight, final-state loss with position and velocity weights, gradient clipping, Adam) and `scripts/05_refine.py`.
3. Add a `RefineConfig` to `config.py` and a row to `gap-F-reference.md`.
4. Validate on the single nominal trajectory against the paper (about 1.24M km → about 3,000 km), then on a 500-trajectory batch.
5. Log the timings from the RTX 4050 laptop.
