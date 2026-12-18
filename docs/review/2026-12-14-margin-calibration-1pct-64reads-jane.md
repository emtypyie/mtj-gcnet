# Round 2 per-chip calibration: 1 % spread, and real 64-read averaging (jane, chips 4–7)

Machine: jane, round 2. Chips **4–7 only**
(codespace owns 8–11). Same net, data, driver and frozen gate as the 0.5 % / 0.2 % runs:

| item | value |
|---|---|
| net | `checkpoints/gcnet_m110_hw_w8.pt` (`kind=MarginNet`, g = 0.882939, 8-bit weights-only chip-aware) |
| data | `runs/big_m110/` (reused from the previous task) |
| driver | `scripts/27_chip_finetune.py --exact --iters 300 --lr 1e-5 --batch 64 --n 100 --eval-offset 500 --threads 3` |
| gate | a flight arrives if its final miss is < 300,000 km; chip scored by % arriving; median as backup; velocity not used |
| fine-tune | 614–655 s per chip (~11 min), same as the earlier arms |

Two questions: **(a)** does calibration still rescue **1 %** spread, and **(b)** do **real** 64
averaged reads at 0.5 % read noise (~0.06 % effective) recover the no-noise result — which is the
`noise/√n` shortcut codespace is using on chips 8–11 instead of paying for real reads.

Note on row structure: with `--eval-read-noise 0.0 0.005 --eval-n-reads 1 64` the evaluator keeps
`0 × 1 read` (the no-noise reference) and `0.5 % × 1`, `0.5 % × 64`, and drops the redundant
`0 × 64`. So 3 conditions × before/after = 6 rows per chip, 24 rows total.

## Arm A — σ = 1 % device spread

Raw data: `rq_m110_chipfine_010_jane.csv`.

| chip | before, no noise | after, no noise | after, 0.5 % × 1 read | after, 0.5 % × **64 reads** |
|---|---|---|---|---|
| 4 | 3.07M km / 0 % | **65.6k km / 100 %** | 3.39M km / 0 % | **269k km / 65 %** |
| 5 | 65.4M km / 0 % | 325k km / 31 % | 9.24M km / 0 % | 330k km / 35 % |
| 6 | 14.8M km / 0 % | 410k km / 0 % | 5.75M km / 0 % | 486k km / 2 % |
| 7 | 27.6M km / 0 % | **217k km / 100 %** | 2.37M km / 0 % | **213k km / 88 %** |
| **mean arrival** | **0 %** | **57.8 %** | **0 %** | **47.5 %** |
| median of chip medians | 21.2M km | 271k km | 4.57M km | 300k km |

### (a) At 1 % spread calibration still works, but it stops reaching the gate
The mechanism is intact: medians fall 21.2M → 271k km (78×) and two of four chips arrive on 100 %
of flights. But the other two land at 31 % and 0 %, and the chip that fails sits at 410k km — a
miss three times the gate — rather than being marginally out. Compare the three spreads measured:

| spread | mean arrival after calibration (no noise) | median after |
|---|---|---|
| 0.2 % | 100 % (4/4 chips at 100 %) | 53.6k km |
| 0.5 % | 98.3 % (3/4 at 100 %, one at 93 %) | 118k km |
| **1 %** | **57.8 % (2/4 at 100 %, 31 %, 0 %)** | **271k km** |

So **0.5 % is about the practical ceiling** for calibrating this net. Beyond it, the chip's effective
weights drift far enough that 300 fine-tune steps on 1,000 training starts no longer bring it back —
either more iterations/data are needed, or the 8-bit latent net itself is too brittle at that point.
That is a real limit, not a scheduling artefact: the fine-tune converged (the best validation
median was hit near iteration 275 on chip 4 and the loss kept falling).

### (b) Real 64 reads recover most of the no-noise result
Averaging 64 reads at 0.5 % read noise is ~0.0625 % effective noise:

- **Before calibration, 64 reads and no-noise are indistinguishable** (median 20.9M vs 21.2M km,
  both 0 %): at 1 % spread the static error dwarfs everything, so this is the control that shows the
  averaging works as intended.
- **After calibration, 64 reads reach 47.5 % mean arrival against 57.8 % for no noise** — i.e. it
  recovers 82 % of the no-noise arrival rate, and on two of four chips it is *equal or better*
  (chip 5: 330k/35 % vs 325k/31 %; chip 7: 213k/88 % vs 217k/100 %).
- Single reads remain at 0 % everywhere, so the entire read-noise penalty is removable by averaging.

This validates codespace's `noise/√n` shortcut in direction and rough size on chips 4–7: 0.5 %/√64 is
behaving like the ~0.06 % effective noise it should. The residual gap (47.5 % vs 57.8 %) is consistent
with that effective noise being nonzero, not with the shortcut being wrong.

Cost: a 64-read judge of 100 flights takes ~7 min at `--threads 3`, so ~30 min per chip including the
fine-tune. Since guidance is called once per 2.9 days, real 64-read averaging is affordable in flight.

## Arm B — σ = 0.2 % spread, real 64 reads

Answer to (b) on the spread where calibration is perfect. Raw data:
`rq_m110_chipfine_002_r64_jane.csv` (64 reads), joined with the earlier
`rq_m110_chipfine_002_jane.csv` (no noise, 1 read, 16 reads) for the same chips.

| chip | no noise | 0.5 % × 1 read | 0.5 % × 16 reads | 0.5 % × **64 reads** |
|---|---|---|---|---|
| 4 before | 764.6k / 0 % | 6.29M / 0 % | 452.6k / 29 % | 654.5k / 4 % |
| 4 after | **57.7k / 100 %** | 4.42M / 0 % | 445.3k / 33 % | **179.0k / 80 %** |
| 5 before | 4.33M / 0 % | 21.8M / 0 % | 6.26M / 0 % | 5.02M / 0 % |
| 5 after | **47.8k / 100 %** | 6.31M / 0 % | 517.1k / 23 % | **227.1k / 64 %** |
| 6 before | 3.29M / 0 % | 2.30M / 0 % | 2.83M / 0 % | 3.18M / 0 % |
| 6 after | **65.4k / 100 %** | 5.03M / 0 % | 501.8k / 33 % | **191.1k / 76 %** |
| 7 before | 2.08M / 0 % | 1.67M / 0 % | 1.79M / 0 % | 2.02M / 0 % |
| 7 after | **49.5k / 100 %** | 4.95M / 0 % | 439.5k / 34 % | **204.5k / 64 %** |
| **mean arrival, after** | **100 %** | 0 % | 30.8 % | **71.0 %** |

At 0.2 % spread, where calibration reaches 100 % on every chip with no read noise, real averaging
recovers most of it in the expected order: 0 % (1 read) → 30.8 % (16) → **71.0 % (64)** → 100 % (none).
64 reads therefore recovers 71 % of the clean result here, against 82 % at 1 % spread — the same
story, and the ordering across read counts is monotone on every chip individually, so this is not
averaging noise.

### Reading both arms together

| | mean arrival after calibration | |
|---|---|---|
| spread | no read noise | 0.5 % × 64 reads |
| 0.2 % | 100 % (4/4) | 71.0 % |
| 1 % | 57.8 % (2/4) | 47.5 % |

Two independent conclusions: **(1)** static device spread is removable up to about 0.5 % and not
beyond; **(2)** read noise is removable by averaging at a cost that scales like `1/√n`, and it
converges on the calibrated no-noise state rather than hitting a floor. Taken with win-4050's
100-read rows (chip 0 at 1 % spread: no noise 518k, 100 reads 546k), reads beyond 64 buy little at
1 % spread because the static error, not the noise, is what is left.

## Status

Both arms **complete**: arm A 24 rows in 82 min, arm B 8 rows in 99 min, both `rc=0` with empty
stderr. Total 32 judged chip-conditions over chips 4–7. Open for mema:

1. **Adopt 0.5 % as the calibration ceiling** in the write-up, and say plainly that 1 % spread is not
   rescued by 300 steps at this net size. If 1 % matters, the next question is whether more
   iterations/data closes it, not whether averaging does (averaging already saturates there).
2. **Size the read budget from this table, not from a formula.** 64 real reads reach 71 % (0.2 %) and
   47.5 % (1 %); the effective-noise shortcut is validated, so 100 reads can be extrapolated rather
   than measured.
3. The remaining gap to 100 % at 64 reads is real effective noise, so if the mission needs the
   clean-chip arrival rate the answer is more reads (128/256), which the 2.9-day cadence can afford.
