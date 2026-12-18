# Cheap fixes for the MTJ chip error: pilot ranking (12 Dec 2026)

mema asked for less error at low cost. Each fix below was tested on the chip simulator. All runs are CPU pilots: 50 held-out flights, 1-2 chips, `zoh`. The net is `hw_pilot_w.pt`: refined2 after 20 chip-aware steps with 8-bit weights, which misses by 1.24M km on an ideal 8-bit chip. Unless a row says otherwise, the chip uses the spec defaults: TMR 150%, DAC 7, ADC 9, 5% spread, 1% read noise. Raw numbers are in `docs/review/artifacts/mtj-pilot/mit_*.csv`.

Pilot numbers vary from chip to chip by up to 10x, so read them as factors, not exact values.

| Rank | Fix | Measured effect (median miss) | Hardware cost |
|---|---|---|---|
| 1 | Chip-aware training (`15_hw_refine.py`) | 8-bit rounding: 17M → 1.0M km (14x) in 20 CPU steps. Moderate chip (DAC 8, ADC 9, 1% spread, 0.5% noise): 65M → 28-50M in 20-30 steps, not converged | None (training compute only) |
| 2 | More ADC bits (9 → 12) | 43M → 4.1M km (10x, no spread or noise) | Medium. A 12-bit SAR ADC costs roughly 4-8x the area and energy of a 9-bit one. On a PCB, the ESP32-S3's own 12-bit ADC (about 9-10 effective bits) or an external 12-16-bit part |
| 3 | ADC range per physical column instead of per layer | ADC 9: 43M → 17.6M km (2.4x). Per slice: 24M | Near zero: a digital gain per column, or a trimmed reference |
| 4 | More DAC bits (7 → 10) | 70M → 30M km (2.3x) | Low to medium (10-bit DACs are cheap) |
| 5 | Lower device spread (5% → 1-2%) | 1.3-2x at the spec defaults, and the chip-to-chip lottery shrinks | Device quality: a fab choice, not something a student can buy. It is a sweep axis for us |
| 6 | Keeping layers digital (hybrid) | First and/or last layer digital: no gain. Hidden layers 1-2 digital: 2-4x, but that is 96% of the weights, so the crossbar would barely be used | First + last layers = 1,152 weights (3.4%), cheap, but it doesn't help |
| 7 | Averaging several reads | 16 reads: about 1.2x with no spread, nothing with 5% spread (the spread error is static) | 4-16x latency and read energy. Poor value |
| 8 | Reference column instead of differential pairs | Worse (open-loop 0.22-0.26 vs 0.09-0.10) | Saves about 45% of cells. Differential pairs stay the choice |
| 9 | Fewer cells per weight (2-4 MTJs = 3-5-bit weights) | Much worse: 5-bit 150M, 4-bit 320M, 6-bit 27M km on an ideal chip | Saves cells, but this net can't use it |
| - | Weight decay (AdamW 1e-3, lr 3e-5) | One noisy pilot: 28M at step 20, then 65M at step 30. Inconclusive | None |

## Best combination so far (tested together)

Chip-aware net + DAC 10 + ADC 12 with per-column range + 0.5% read noise:
- No spread: 15-19M km.
- 1% spread: 13M on one chip, 130M on the other.

That is 5-20x better than the spec-default chip (110-280M km), but still 20-30x worse than the float net (644k km). The stand-in net was not trained on these settings. This combination is the main thing to train for on the GPU.

## What limits us

The refined guidance net is extremely sensitive: the float net already fails at 0.1% random weight noise. One likely reason is that a time-optimal transfer has no thrust margin. The thrust is always at full value and the arrival time is fixed, so a small steady error in thrust direction can't be made up later. Hardware fixes buy factors of 2-10. The rest has to come from training, and possibly from giving the controller some margin (for example a slightly longer flight time, or a terminal correction phase). That last option changes the task, so it is mema's decision.

## Update: big refined2 is now the reference net

The laptop's big refined2 (100k trajectories, endgame-dense) misses by a median of 134.5k km on the 500 eval starts. Every chip run from now on starts from it (`gcnet_big_refined2.pt`). A quick cloud check on 50 starts shows it needs even more precision than the old net:

| Weights (ideal chip) | Old refined2 | Big refined2 |
|---|---|---|
| Float | 644k km | 101k km |
| 8-bit | 17M | 72M |
| 12-bit | 2.1M | 5.6M |
| 14-bit | 780k | 543k |

Chip-aware training with 8-bit weights took it from 72M to 1.3M km in 10 CPU steps (lr 1e-5) before it started to oscillate. The laptop runs therefore use lr 3e-6.
