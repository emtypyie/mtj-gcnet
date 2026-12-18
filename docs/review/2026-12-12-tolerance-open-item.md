# Open item: how to score a chip as "failed" (12 Dec 2026, evening)

Recorded at mema's request, so it isn't lost. Nothing here is frozen. The tolerance is still mema's decision.

## The finding (jane's overnight RQ3 job, big refined2, preliminary)

- The proposed tolerance is 2× the big refined2 float p95, which comes to about **710k km / 65 m/s**.
- A **clean 14-bit chip at WER 0** gives a median miss of **534k km** and a p95 of **771k km**.
- So a test of the form "chip fails if its p95 > 710k km" marks **every perfect chip as failing**. A median-based test works: 534k is well under 710k.
- For now the overnight report quotes both:
  - median > 710k km (primary, from the float net);
  - p95 > 2× the clean chip's own p95, about 1.54M km (secondary, relative to the chip).

## Proposed fix (not frozen)

- Score **each flight**: a flight succeeds if its miss is under 710k km and its velocity error is under the velocity tolerance.
- Score **each chip** by the **% of flights that arrive**. Report the median miss as a backup. Do not use p95 for the pass/fail test.
- This has to be settled before the tolerance freeze. It changes every RQ2–RQ4 "chip fails" count.

## Early RQ3 shape (n = 20 chips, too small to claim)

- At WER 1e-6, the median chip is untouched, but **15–30% of chips fail**, each from a single flip in a high slice.
- The **directional (asymmetric) arm fails about 2× as often** as its matched symmetric twin. That is the RQ3 effect we're looking for, but it needs more chips before anyone quotes it.
- This also supports the proposed top-slice write protection (gap E thread).

## Decision (13 Dec 2026, mema)

- **Task:** fly with a **10% time margin** (T × 1.10). The expert is time-optimal for g = 0.8829 · Γ.
- **Success:** a flight succeeds if its final miss is **under 300,000 km**. Each chip is scored by its **% of flights arriving**, with the median miss as a backup. p95 is not used for pass/fail.
- Velocity tolerance: not frozen. Report it.
- Everything above that was scored against 710k km must be re-scored at 300k km.
