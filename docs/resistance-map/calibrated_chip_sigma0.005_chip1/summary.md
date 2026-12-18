# Resistance map summary: calibrated chip, 0.5% spread, chip seed 1

- net: checkpoints/gcnet_m110_hw_w8.pt
- device spread: 0.5% (log-normal)
- chip seed: 1
- calibration: {'iters': 300, 'lr': 1e-05, 'batch': 64, 'exact': True, 'seconds': 908}
- numpy rebuild vs simulator, max rel. error per layer: [1.472762461731962e-07, 2.801900840740999e-07, 5.338646996516579e-07, 3.1256193111809413e-07]
- flights before calibration: {'read_noise': 0.0, 'n': 100, 'median_km': 215802.703125, 'pct_arrived': 77.99999713897705}
- flights after calibration: [{'read_noise': 0.0, 'n': 100, 'median_km': 51012.7109375, 'pct_arrived': 100.0}, {'read_noise': 0.0005, 'n': 100, 'median_km': 100039.125, 'pct_arrived': 95.99999785423279}]

| Layer | in x out x slices x 2 | cells | P | AP | R_P min / mean / max / std (ohm) | R_AP min / mean / max / std (ohm) | changed vs ideal (cells / weights) |
|---|---|---|---|---|---|---|---|
| 0 | 6 x 128 x 7 x 2 | 10752 | 2985 | 7767 | 5907 / 5999.7 / 6119 / 30.0 | 14691 / 15000.9 / 15259 / 75.6 | 9 / 3 |
| 1 | 128 x 128 x 7 x 2 | 229376 | 47013 | 182363 | 5888 / 6000.1 / 6125 / 29.9 | 14672 / 15000.2 / 15315 / 74.9 | 475 / 243 |
| 2 | 128 x 128 x 7 x 2 | 229376 | 38363 | 191013 | 5883 / 6000.0 / 6150 / 30.1 | 14663 / 15000.1 / 15349 / 74.8 | 199 / 107 |
| 3 | 128 x 4 x 7 x 2 | 7168 | 1905 | 5263 | 5895 / 6001.0 / 6108 / 30.0 | 14716 / 15000.4 / 15293 / 75.4 | 542 / 137 |

Total: 476672 cells, 90266 P, 386406 AP. R_P 5883 / 6000.0 / 6150 / 30.0; R_AP 14663 / 15000.2 / 15349 / 74.9.
Cells whose state differs from the ideal chip: 1225.
