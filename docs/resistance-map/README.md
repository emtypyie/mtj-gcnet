# Resistance map

This folder has the guidance network written out as MTJ cell resistances: what a physical crossbar would actually have to hold. It was made with `code/scripts/45_export_resistances.py` (run from `code/`), using the seed-0 time-margin, chip-aware 8-bit net `code/checkpoints/gcnet_m110_hw_w8.pt`.

Chip settings (same as the paper): 8-bit weights with a per-column digital scale, differential sign-magnitude encoding (7 magnitude bit slices on a "pos" and a "neg" column, one bit per cell), a 1 bit is the parallel (P) state, R_P = 6 kΩ, TMR = 150% so R_AP = 15 kΩ, ideal DAC and ADC, biases and input scaling kept digital.

## Two chips

| Folder | What it is | Flights (100 held-out starts, < 300,000 km) |
|---|---|---|
| `ideal_chip/` | no device spread, every cell exactly 6,000 or 15,000 Ω | 100% arrive, median 135,387 km |
| `calibrated_chip_sigma0.005_chip1/` | 0.5% log-normal cell spread (chip seed 1), then the per-chip calibration from the paper (300 iterations, lr 1e-5, batch 64, exact) | before calibration 78% (median 215,803 km); after 100% (median 51,013 km); with 0.05% read noise 96% (median 100,039 km) |

Both chips have 476,672 cells. On the calibrated chip R_P ranges 5,883–6,150 Ω (mean 6,000.0, std 30.0) and R_AP ranges 14,663–15,349 Ω (mean 15,000.2, std 74.9). Calibration changed the state of 1,225 cells (490 weights) compared with the ideal chip. Per-layer numbers are in each folder's `summary.md` / `summary.json`.

The calibrated chip's smaller median miss comes from the 300 calibration steps on that one chip, not from the spread. The ideal chip was not calibrated.

## Files per chip

| File | Contents |
|---|---|
| `layer<L>.npz` | `R_ohm` (in, out, slice, sign) in ohms, `state_P` (True = P), `q_int` (out, in) stored 8-bit integer weight, `s_w` per-output digital scale, `bias`, DAC settings, nominal R_P and TMR |
| `layer<L>_R_ohm.csv` | rows = crossbar inputs, columns = `o<out>_b<slice>_<pos|neg>`, resistance in ohms |
| `layer<L>_qint.csv` | rows = outputs, columns = inputs, the integer weight |
| `summary.json`, `summary.md` | R_P / R_AP statistics, cells per state, cells changed vs the ideal chip, rebuild check, flight results |

Layer shapes (in × out): 6×128, 128×128, 128×128, 128×4. Each weight uses 7 slices × 2 cells.

## How to read a weight back

With G = 1/R, ΔG = 1/R_P − 1/R_AP (nominal values), a layer computes

y_j = s_w[j] · Σ_i x_i · Σ_k 2^k (G[i, j, k, pos] − G[i, j, k, neg]) / ΔG + bias[j]

where x is the layer input (the standardised state for layer 0, softplus outputs after that). The script checks this: recomputing every layer's output in numpy from the saved resistances alone matches the simulator to within 5.3×10⁻⁷ (relative) on both chips. The run log is `docs/resistance-map-run.log`.
