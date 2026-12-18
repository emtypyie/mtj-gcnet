# Resistance map summary: ideal 8-bit chip (no spread)

- net: checkpoints/gcnet_m110_hw_w8.pt
- device spread: 0
- numpy rebuild vs simulator, max rel. error per layer: [1.9765701498350603e-07, 3.128923672784966e-07, 3.066147813893159e-07, 2.406086613657114e-07]
- flights: [{'read_noise': 0.0, 'n': 100, 'median_km': 135386.921875, 'pct_arrived': 100.0}]

| Layer | in x out x slices x 2 | cells | P | AP | R_P min / mean / max / std (ohm) | R_AP min / mean / max / std (ohm) |
|---|---|---|---|---|---|---|
| 0 | 6 x 128 x 7 x 2 | 10752 | 2988 | 7764 | 6000 / 6000.0 / 6000 / 0.0 | 15000 / 15000.0 / 15000 / 0.0 |
| 1 | 128 x 128 x 7 x 2 | 229376 | 46992 | 182384 | 6000 / 6000.0 / 6000 / 0.0 | 15000 / 15000.0 / 15000 / 0.0 |
| 2 | 128 x 128 x 7 x 2 | 229376 | 38376 | 191000 | 6000 / 6000.0 / 6000 / 0.0 | 15000 / 15000.0 / 15000 / 0.0 |
| 3 | 128 x 4 x 7 x 2 | 7168 | 1525 | 5643 | 6000 / 6000.0 / 6000 / 0.0 | 15000 / 15000.0 / 15000 / 0.0 |

Total: 476672 cells, 89881 P, 386791 AP. R_P 6000 / 6000.0 / 6000 / 0.0; R_AP 15000 / 15000.0 / 15000 / 0.0.
