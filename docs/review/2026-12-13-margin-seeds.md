# Time-margin seed replicates on a GitHub Codespace (seeds 1–3, 13 Dec 2026)

**Status: all three seeds (1, 2, 3) complete.** This note covers the
codespace runs. It repeats the single-seed
time-margin pilot of `2026-12-13-robustness-pilots.md` §4 on new data seeds (s = 1, 2, 3), scored at
the frozen tolerance. The final mean ± spread over seeds 1–3 is in the results table.

## The frozen task (mema, 13 Dec)

- Fly the transfer with a **10% time margin (T × 1.10)**; the expert is time-optimal for a weaker
  engine `g · Γ`, g = 0.8829 (a 12% thrust margin). See `gcnet/margin.py`.
- **Success: a flight arrives if its final position miss is under 300,000 km.** A chip is scored by
  the **% of its flights that arrive**; the median miss is the backup. p95 is not a pass/fail test;
  velocity is reported only.
- Results scored at the old 710k proposal are void. Everything here is at 300k.

## Setup

- **Machine:** this environment reports **2 logical cores, no GPU** (the run prompt assumed 4 cores;
  the wall-clock below is therefore ~2x the prompt's estimate). Code from `git pull` at `c56882d`
  plus the pull that brought jane's RQ3 protection.
- Python 3.12 venv, CPU torch 2.15.0, `scripts/check_env.py` ends **ALL GOOD** (costate residual
  8.7e-11). One thread per job, at most two jobs at once (the two arms run in parallel).
- **Only shared file patched: `scripts/21_robust_eval.py`** — added `--tol-km` (default 300000) and a
  `pct_under_tol` column next to the old `pct_under_710k`. No other shared file touched.
- **`--polish-dt`:** the pull that landed mid-run added `--polish-dt` to `19_margin_pilot.py`
  (**default 0.01**). To keep every seed identical to the pilot (which polished at
  `control_dt = 0.05`) and to seed 1's already-finished no-margin polish, the runner pins
  **`--polish-dt 0.05`** on both arms. (If the margin work later adopts 0.01, all seeds must be
  re-polished; do not mix.)
- Data: `18_margin_data.py --k 1.10 --n-train 6000 --n-eval 1000 --seed s` (margin) and
  `02_generate_data.py --n-train 6000 --seed s` (no-margin). BC 60 epochs lr 1e-4 warm from
  `gcnet_big_refined2.pt`; line-search refinement; 150 Adam steps polish; chip-aware 8-bit
  (`20_flat_pilot.py --method q8 --sigma 0 --iterations 150 --lr 3e-6`, margin arm adds
  `--throttle-lr 1e-4`); judged by `21_robust_eval.py` (500 float/noise flights, 4 chips × 100
  flights for the chip conditions).
- The **`clean` row is the latent float net**, which is unusable after STE chip-aware training (a
  known effect, ~35–65M km). Judge q8 nets by the `q8` / `chip_*` rows, never by `clean`.

## Results

Median miss (km) / **% of flights under 300k** for the chip-aware 8-bit nets, seeds 1–3. `q8` = 8-bit
per-column weights (equals the ideal 8-bit MTJ chip); `chip_ideal8` is the same on the full `mtj.py`
simulator.

| arm | seed | `q8` (median / <300k) | `chip_ideal8` (median / <300k) | `chip_mitig` | `q8_lsb0.1` |
|---|---|---|---|---|---|
| **T×1.10** | 1 | 406k / **31.4%** | 373k / **34.0%** | 69.6M / 0% | 7.95M / 1.0% |
| **T×1.10** | 2 | 363k / **40.4%** | 324k / **46.0%** | 67.5M / 0% | 9.88M / 0.4% |
| **T×1.10** | 3 | 265k / **55.0%** | 242k / **56.0%** | 85.4M / 0% | 8.99M / 1.0% |
| **T×1.10** | mean±sd (1–3) | 345k ± 59k / **42.3 ± 9.7%** | 313k ± 54k / **45.3 ± 9.0%** | ~74M / 0% | — |
| **T×1.00** | 1 | 706k / **12.0%** | 783k / **13.0%** | 14.6M / 0% | 3.05M / 0.6% |
| **T×1.00** | 2 | 1.33M / **0.0%** | 1.33M / **0.0%** | 16.2M / 0% | 4.72M / 0% |
| **T×1.00** | 3 | 626k / **0.0%** | 617k / **0.0%** | 15.6M / 0% | 4.22M / 0.4% |
| **T×1.00** | mean±sd (1–3) | 887k ± 315k / **4.0 ± 5.7%** | 909k ± 304k / **4.3 ± 6.1%** | ~15M / 0% | — |

`chip_mitig` = TMR 150%, spread 1%, read noise 0.5%, 8-bit weights, DAC 10, ADC 12 (per-column
range); `chip_spec` = `MTJConfig` defaults. Both arms are **0% at 300k** on both realistic chips.

For context, the pilot's seed 0 (pre-freeze, scored at 710k only) had T×1.10 `q8` median 280k / 99.4%
<710k and T×1.00 682k / 51.6% <710k. Its **300k fraction was not logged**, so seed 0 is shown for
median only; it cannot be placed in the <300k column without re-flying that net (its checkpoint was
not kept).

## What the three seeds say

- **The margin is real, but the pilot's 710k headline was optimistic at the frozen 300k bar.** On the
  ideal 8-bit chip across seeds 1–3, T×1.10 arrives **42.3 ± 9.7%** of flights under 300k vs
  **4.0 ± 5.7%** for T×1.00 — a **~10× improvement in the mean arrival rate** (medians **345k vs
  887k km**, ~2.6× closer). The margin arm is better on every seed (31 / 40 / 55% vs 12 / 0 / 0%).
  But even the best seed reaches only 55%, so "nearly every flight arrives" at 300k is not supported;
  the pilot's 99% was a 710k number.
- **Random device error still dominates.** `chip_mitig` (1% spread, 0.5% read noise, DAC 10 / ADC 12)
  gives **0% arrivals for both arms** — the margin does not rescue a chip with random error, matching
  the pilot and the win-4050/codespace noise-immunity findings.
- **Absolute numbers are well below "nearly every flight arrives".** At 300k, even the best arm fails
  ~55% of flights on the ideal chip on average, so the 300k tolerance plus 8-bit quantisation is the
  binding constraint (consistent with jane's RQ3 clean-chip ceiling of ~11% for a 14-bit net; this
  margin/8-bit net averages ~45% and peaks at 56% on one seed).

## Caveats

- All three seeds are in; the numbers above are the mean ± population sd over seeds 1–3 (n = 3, so the
  spread is a rough indicator, not an error bar).
- Small data (6k trajectories/arm), warm-started from a T×1.00 net, short CPU runs; one arm flown on
  its own start-state set (same generator/seeds, different nominal).
- This environment is 2-core, not the 4-core the prompt assumed, so this is a slow replicate, not a
  faster one. Data and checkpoints stay in the git-ignored `code/runs/`.

## Files

- `docs/review/artifacts/margin-seeds/cs_s1.csv`, `cs_s2.csv`, `cs_s3.csv` — raw judge CSVs (a
  `pct_under_tol` column added by the `21_robust_eval.py` patch).
- Code: `scripts/21_robust_eval.py` (`--tol-km`, `pct_under_tol`).
- Runner (local, git-ignored): `code/runs/cs_run/runner.sh`, `summarize.py`, logs `cs_*.log`.
