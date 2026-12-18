# Nominal transfer time: 5.39 yr (ours) vs 4.62 yr (paper)

12 Dec 2026, cloud session (4-core CPU, no GPU). Script: `code/scripts/17_check_nominal_tof.py`.

## Short answer

We could not find the cause inside our code. With the printed problem data, **5.392 yr is the only time-optimal extremal we can find, and no control we tried reaches the target faster.** Everything we can check from the paper matches our setup. The most likely explanation is that the paper's 4.62 yr came from slightly different settings than the ones printed (or a mistake in the paper). We can't confirm that without the authors' code.

**Decision:** keep our 5.392 yr nominal. The dynamics, the expert and the datasets do not change, so no data needs to be regenerated. In the paper, report our T and say that it differs from the published value.

## What was checked

| Check | Result |
|---|---|
| Constants vs Table 1 of 2404.16908 (Γ = 0.1 mm/s², R = 1.3 AU, μ_sun, start state, target state) | Identical to `gcnet/dynamics.py` |
| Dynamics (Eq. 1) | Identical (frame terms, thrust term) |
| Start state vs its source paper. The transfer comes from Izzo & Origer, "Neural representation of a time optimal, constant acceleration rendezvous", Acta Astronautica 204 (2023), arXiv 2203.15490. That paper gives the start as Kepler elements (a = 2.687 AU, e = 0.23, i = 0.116, Ω = 3.137, ω = 4.453, E = 3.01 rad), with the rotating frame aligned with the inertial one at t0 | Converting those elements reproduces Table 1 to the printed digits: position to 1e-7 AU, rotating-frame velocity (−48.172, 18.299, 0.641) km/s. The printed velocity also only matches if R = 1.3 AU is used for the frame rate. So the start state, R and the frame are consistent |
| Paper's 4.62 yr | Stated in both papers for this same orbit (2203.15490: R = 1.3 AU, t_f* = 4.62 yr, "no other root exists via multiple restarts") |
| Units | TU = sqrt(AU³/μ) = 58.13 d, year = 365.25 d. No simple unit slip turns 33.879 TU into 4.62 yr (2π-years give the same 5.39) |
| Costate signs | Ours pass a finite-difference check of H. The paper prints the opposite sign on the frame terms (in both papers). Re-solving with the printed signs gives no 4.62 yr solution either (closest passes at 5.6–6.3 yr) |

## Global search over all extremals

Every extremal that ends at the target is fixed by its final costate λ_f (a point on the unit 6-sphere) and a flight time. So searching over λ_f covers every candidate, not just the ones near an initial guess.

- **Scan:** 200,000 random λ_f, each integrated backwards from the target for 40 TU (6.4 yr), batched RK4 at h = 0.01. For each one we kept its closest pass to the start state and the time of that pass. This took 391 s.
- **Polish:** the 12 closest passes (distance 0.057–0.11 in AU/VU, at 4.50–4.73 yr) were handed to the exact scipy shooting solver. **All 12 converged to the same solution: T = 5.3922 yr**, residual below 1e-12, with the same λ_f as `nominal_solution.json`.
- An earlier random multistart (64 starts, T guess 0.7–1.1 × 4.62 yr) had also found only this solution (7 of 64 converged).

## Independent direct check (no Pontryagin)

Piecewise-constant thrust direction (120 segments), RK4, with L-BFGS minimising the final miss at a fixed flight time. It was warm-started from our optimal control and the flight time was then shortened step by step.

| Fixed flight time | Smallest final miss found |
|---|---|
| 5.392 yr | 22k km, 3.7 m/s (the limit of 120 segments) |
| 5.3 yr | 833k km, 146 m/s |
| 5.2 yr | 2.08M km, 400 m/s |
| 5.1 yr | 3.73M km, 1,082 m/s |

(Stopped at 5.1 yr to save time; the miss grows steadily as T shrinks.)

So the target stops being reachable just below 5.39 yr. This is a local check (it starts from our solution), so on its own it is not a proof. Together with the global scan, though, it makes a 4.62 yr transfer under the printed data very unlikely.

## How sensitive T is to thrust (`--gamma-sweep`)

Continuing our solution in Γ:

| Γ (mm/s²) | 0.100 | 0.1025 | 0.105 | 0.1075 | 0.110* | 0.1125* | 0.115 | 0.120 | 0.125 |
|---|---|---|---|---|---|---|---|---|---|
| T (yr) | 5.392 | 5.297 | 5.191 | 5.055 | 4.81 | 4.49 | 4.286 | 4.117 | 3.991 |

\* = not converged (residual 1e-3): the solution changes branch there.

So 4.62 yr would need Γ of about 0.11 mm/s² (10% more thrust), right where the solution family switches branch. A 17% change in T is a big effect, but the problem is sensitive near that branch switch. This is a guess at what might differ in the authors' setup, not a finding.

## What this changes

- Nothing in the code or the data. `TOF_NOMINAL` (4.62 yr) stays in `dynamics.py` only as the paper's reference value. It is not used as a constraint.
- Comparisons with the paper's nominal-trajectory numbers (1.24M → 2,991 km) remain "not directly comparable": our transfer is 17% longer.
- Possible follow-up (optional): email the authors for their nominal λ0/T, or check the ESA ACT GitHub for released code (GitHub code search needs a login, which the cloud browser doesn't have).
