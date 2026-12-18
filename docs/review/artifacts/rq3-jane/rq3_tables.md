# RQ3 sweep summary: `rq3_jane_dedup.csv`

A chip fails if its own batch statistic exceeds the proposed (not frozen) tolerance **710,000 km / 65 m/s** (2x big-refined2 p95). The symmetric twin is matched on realised flip count per chip seed.

## Per setting

| WER | protocol | wer_ratio | arm | chips | median realised flip rate | median chip miss (km) | median chip p95 (km) | frac chips median > tol | frac chips p95 > tol | frac chips vel > tol | chips with a diverged flight |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | reset_then_write | 1 | asym | 2 | 0.00e+00 | 534,226 | 770,712 | 0.00 | 1.00 | 0.00 | 0 |
| 0 | reset_then_write | 1 | sym | 2 | 0.00e+00 | 534,226 | 770,712 | 0.00 | 1.00 | 0.00 | 0 |
| 1e-07 | overwrite | 1 | asym | 100 | 0.00e+00 | 534,226 | 770,712 | 0.05 | 0.99 | 0.05 | 0 |
| 1e-07 | overwrite | 1 | sym | 100 | 0.00e+00 | 534,226 | 770,712 | 0.01 | 1.00 | 0.01 | 0 |
| 1e-07 | overwrite | 30 | asym | 100 | 0.00e+00 | 534,226 | 770,712 | 0.03 | 0.99 | 0.03 | 0 |
| 1e-07 | overwrite | 30 | sym | 100 | 0.00e+00 | 534,226 | 770,712 | 0.01 | 1.00 | 0.01 | 0 |
| 1e-07 | reset_then_write | 1 | asym | 100 | 0.00e+00 | 534,226 | 770,712 | 0.01 | 1.00 | 0.01 | 0 |
| 1e-07 | reset_then_write | 1 | sym | 100 | 0.00e+00 | 534,226 | 770,712 | 0.01 | 1.00 | 0.01 | 0 |
| 1e-06 | overwrite | 1 | asym | 100 | 1.13e-06 | 534,226 | 770,712 | 0.18 | 0.89 | 0.14 | 0 |
| 1e-06 | overwrite | 1 | sym | 100 | 1.13e-06 | 534,226 | 770,712 | 0.12 | 0.92 | 0.12 | 0 |
| 1e-06 | overwrite | 30 | asym | 100 | 1.13e-06 | 534,226 | 770,712 | 0.13 | 0.96 | 0.11 | 0 |
| 1e-06 | overwrite | 30 | sym | 100 | 1.13e-06 | 534,226 | 770,712 | 0.12 | 0.92 | 0.12 | 0 |
| 1e-06 | reset_then_write | 1 | asym | 100 | 1.13e-06 | 534,226 | 770,712 | 0.17 | 0.91 | 0.15 | 0 |
| 1e-06 | reset_then_write | 1 | sym | 100 | 1.13e-06 | 534,226 | 770,712 | 0.12 | 0.92 | 0.12 | 0 |
| 1e-05 | overwrite | 1 | asym | 100 | 1.02e-05 | 3,265,054 | 3,493,532 | 0.82 | 0.91 | 0.82 | 0 |
| 1e-05 | overwrite | 1 | sym | 100 | 1.02e-05 | 3,258,687 | 3,777,688 | 0.80 | 0.92 | 0.81 | 0 |
| 1e-05 | overwrite | 30 | asym | 100 | 1.02e-05 | 2,068,007 | 2,355,775 | 0.67 | 0.84 | 0.66 | 0 |
| 1e-05 | overwrite | 30 | sym | 100 | 1.02e-05 | 3,258,687 | 3,777,688 | 0.80 | 0.92 | 0.81 | 0 |
| 1e-05 | reset_then_write | 1 | asym | 100 | 1.02e-05 | 3,169,217 | 3,418,792 | 0.78 | 0.89 | 0.79 | 0 |
| 1e-05 | reset_then_write | 1 | sym | 100 | 1.02e-05 | 3,258,687 | 3,777,688 | 0.80 | 0.92 | 0.81 | 0 |
| 0.0001 | overwrite | 1 | asym | 100 | 9.98e-05 | 28,982,388 | 31,335,751 | 0.99 | 1.00 | 0.99 | 0 |
| 0.0001 | overwrite | 1 | sym | 100 | 9.98e-05 | 41,483,312 | 43,752,248 | 1.00 | 1.00 | 1.00 | 0 |
| 0.0001 | overwrite | 30 | asym | 100 | 9.98e-05 | 21,130,386 | 22,333,068 | 0.99 | 1.00 | 0.99 | 0 |
| 0.0001 | overwrite | 30 | sym | 100 | 9.98e-05 | 41,483,312 | 43,752,248 | 1.00 | 1.00 | 1.00 | 0 |
| 0.0001 | reset_then_write | 1 | asym | 100 | 9.98e-05 | 45,450,396 | 50,997,332 | 1.00 | 1.00 | 1.00 | 0 |
| 0.0001 | reset_then_write | 1 | sym | 100 | 9.98e-05 | 41,483,312 | 43,752,248 | 1.00 | 1.00 | 1.00 | 0 |

## Fraction of chips failing, pooled over protocols/ratios

| WER | arm | chips | frac median > tol | frac p95 > tol | median chip miss (km) |
|---|---|---|---|---|---|
| 0 | asym | 2 | 0.00 | 1.00 | 534,226 |
| 0 | sym | 2 | 0.00 | 1.00 | 534,226 |
| 1e-07 | asym | 300 | 0.03 | 0.99 | 534,226 |
| 1e-07 | sym | 300 | 0.01 | 1.00 | 534,226 |
| 1e-06 | asym | 300 | 0.16 | 0.92 | 534,226 |
| 1e-06 | sym | 300 | 0.12 | 0.92 | 534,226 |
| 1e-05 | asym | 300 | 0.76 | 0.88 | 3,022,119 |
| 1e-05 | sym | 300 | 0.80 | 0.92 | 3,258,687 |
| 0.0001 | asym | 300 | 0.99 | 1.00 | 28,982,388 |
| 0.0001 | sym | 300 | 1.00 | 1.00 | 41,483,312 |

## Paired asymmetric vs symmetric twin

Same chip seed per pair, so the symmetric arm has the same realised flip count. Ratio = asym / sym chip median miss; >1 means the asymmetric directionality hurt.

| WER | protocol | wer_ratio | pairs | asym worse | median asym (km) | median sym (km) | median ratio | p90 ratio |
|---|---|---|---|---|---|---|---|---|
| 0 | reset_then_write | 1 | 2 | 0 | 534,226 | 534,226 | 1.000 | 1.000 |
| 1e-07 | overwrite | 1 | 100 | 10 | 534,226 | 534,226 | 1.000 | 1.000 |
| 1e-07 | overwrite | 30 | 100 | 8 | 534,226 | 534,226 | 1.000 | 1.000 |
| 1e-07 | reset_then_write | 1 | 100 | 5 | 534,226 | 534,226 | 1.000 | 1.000 |
| 1e-06 | overwrite | 1 | 100 | 40 | 534,226 | 534,226 | 1.000 | 3.068 |
| 1e-06 | overwrite | 30 | 100 | 46 | 534,226 | 534,226 | 1.000 | 2.611 |
| 1e-06 | reset_then_write | 1 | 100 | 44 | 534,226 | 534,226 | 1.000 | 3.701 |
| 1e-05 | overwrite | 1 | 100 | 50 | 3,265,054 | 3,258,687 | 1.022 | 13.273 |
| 1e-05 | overwrite | 30 | 100 | 37 | 2,068,007 | 3,258,687 | 0.538 | 10.000 |
| 1e-05 | reset_then_write | 1 | 100 | 43 | 3,169,217 | 3,258,687 | 0.736 | 7.088 |
| 0.0001 | overwrite | 1 | 100 | 40 | 28,982,388 | 41,483,312 | 0.598 | 5.190 |
| 0.0001 | overwrite | 30 | 100 | 32 | 21,130,386 | 41,483,312 | 0.498 | 2.753 |
| 0.0001 | reset_then_write | 1 | 100 | 48 | 45,450,396 | 41,483,312 | 0.950 | 7.871 |
