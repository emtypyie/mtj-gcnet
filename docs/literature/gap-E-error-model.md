# Gap E error model for RQ3 (asymmetric MTJ write errors)

*12 Dec 2026. Implements Part E of `docs/gap-E-asymmetric-errors.md`. Code: `code/gcnet/mtj_errors.py`, run script `code/scripts/16_mtj_errors.py`. Parameters: `MTJConfig` in `code/gcnet/config.py` (table in `docs/gap-F-reference.md` §5).*

## What it does

The model acts on **stored cell states** (P or AP), not on weights. The crossbar in `gcnet/mtj.py` bit-slices each weight onto binary cells, the error model corrupts those cells, and the chip's own decoder turns them back into currents. So the same model works for the G&CNET and for a binary classifier.

| Ingredient | Setting | Source |
|---|---|---|
| Programming protocol decides which writes happen | `programming`: `reset_then_write` (only P→AP writes, so only P→AP failures), `reset_ap_then_write` (only AP→P), `overwrite` (random previous contents, a cell already in its target state needs no write), `iid` (symmetric M0 baseline: every cell flips at the same rate) | Part E-2.1 |
| Directional write error rate | `wer_ratio` = p(AP→P) / p(P→AP) | Ray 2604.22574 (0.003 vs 0.09, ratio 30); Le 2025 (about 100× the other way) |
| Per-cell spread | log-normal factor with mean 1, `wer_lognormal_sigma` | Imamura 2209.13828 |
| Back-hopping cells | fraction `backhop_frac` with an error floor `backhop_floor` in `backhop_dir` | Devolder 2006.05108; Yuan DATE 2023 |
| Equal mean BER | `ber_match="exact"`: exactly round(`wer_mean` × cells) flips on the actual weight map, placed in proportion to each cell's rate. `expected` matches on average. `none` uses `wer_mean` as p(P→AP) directly | Part E-2.2 |
| Matched symmetric baseline | `symmetric_twin(cfg)`: same `wer_mean`, `iid` flips, no direction, no spread. With `exact` it has the same flip count as the asymmetric chip, so the two differ only in where the flips land | Part E-2.2 |
| Read disturb | `ReadDisturb(chip, cfg)`: one-way flips during flight, `read_disturb_p` per cell per network call, direction `read_disturb_dir` (STT AP→P, SOT P→AP) | Cho & Gupta 2306.05219 |
| Encoding and state mapping | already chip options in `mtj.py` (`encoding` differential or reference, `state_map` 1=P or 1=AP); `exposure()` counts the cells in each write direction, and `weight_shift_report()` gives the mean and RMS integer-weight shift per layer | Part E-2.3, E-3 |

## The hook in `mtj.py`

Set `wer_model="gapE"`. Then `MTJLinear._program` calls `mtj_errors.program_states()` and returns. The chip also keeps `want_P`, `is_P` and `ref_is_P` (non-persistent buffers) for read disturb and the weight-shift report. With `wer_model="basic"` (the default), nothing changes. The self-test checks that a gapE chip with zero error rates gives exactly the same outputs as a basic chip.

## How to run

```
cd code
python -m gcnet.mtj_errors                      # self-test, no data needed (~15 s on CPU)
python scripts/16_mtj_errors.py --run baseline --set weight_bits=14 adc_bits=none dac_bits=none \
    --wer 1e-5 1e-4 --wer-ratio 0.01 1 100 --programming overwrite reset_then_write \
    --encoding differential reference --twin --chips 5 --n 100 --out rq3_pilot
```

`--twin` flies the matched symmetric chip next to every asymmetric chip, with the same chip seed. `--set` takes any `MTJConfig` field. The CSV goes to `runs/<run>/mtj_sweep/<out>.csv` and has the flip counts per direction, the mean weight shift, read-disturb flips, the open-loop error and the miss statistics.

## Self-test results (cloud CPU)

All checks pass:
- reset-then-write gives only P→AP failures;
- exact matching hits the target count;
- the overwrite failure ratio comes out near the requested 30 (37.5 measured on 200k synthetic cells);
- with no matching, Ray's rates come back as 0.0028 / 0.089;
- the symmetric twin has the same flip count and flips P and AP cells at the same rate;
- the back-hopping count is as expected;
- error-free states decode to the quantised weights for both encodings;
- the read-disturb count matches 1 − (1 − p)^reads;
- reset restores the chip.

Weight-shift report on a random GCNet, WER 10⁻², reset-then-write, 8-bit:
- differential encoding: mean shift −0.5 to +0.2 integer steps, RMS about 10;
- reference column: mean +0.6 to +3.6, RMS 15 to 27.

This fits Part E-2.3: the differential pair cancels most of the mean shift, and a reference column does not. It is a single random net and one chip, so treat it as a sanity check, not a result.

## Smoke test on toy data (not a result)

This used `gcnet_refined2.pt` with 14-bit weights and an ideal ADC/DAC, on a 40-trajectory toy eval set (`runs/tiny`, generated in the sandbox). There were 2 chips per setting and 40 flights.

At a realised WER of 10⁻³, every setting (both ratios, both protocols, both encodings, asymmetric and symmetric) missed by 3×10⁷ to 4×10⁸ km median. The pipeline works, but 10⁻³ is far past where this net breaks. MSB flips dominate, because one flip of the top slice is half of full scale. This led to the lower range in the next section.

## Error-rate range for RQ3 (changed 12 Dec 2026)

mema approved lowering the range. `wer_grid` in `config.py` is now **10⁻⁷, 10⁻⁶, 10⁻⁵, 10⁻⁴**. It used to be 10⁻⁴ to 5 × 10⁻². `wer_mean` is the **realised** rate, after any write-verify.

### Why this range is realistic

| What | Number | Source (opened 12 Dec) |
|---|---|---|
| Raw fast STT writes, no verify | 0.003 (P→AP) and 0.09 (AP→P) at a 10 ns pulse | Ray et al., arXiv 2604.22574 (gap E, Map #4) |
| Cache architectures built to survive bad raw writes | they tolerate a raw MTJ WER of up to 2%, using ECC and re-writes | Sun, Liu, Min, Zheng, Zhang, IEEE Trans. Magnetics 48(8), 2346–2351 (2012), https://sites.ecse.rpi.edu/~tzhang/pub/STTTVLSI2012.pdf |
| Good devices with proper pulses | 5 ns writes. All 256 devices reach a 10⁻⁶ write-error floor, and one device was shown below 10⁻¹⁰. At 3 ns, 94% of 64 devices reach 10⁻⁶ | Hu et al. (IBM), IEEE Magnetics Letters 2019, doi 10.1109/LMAG.2019.2928243, https://research.ibm.com/publications/reliable-5-ns-writing-of-spin-transfer-torque-mram |
| Practical low-WER regime, and the spread between cells | The authors work in the "low WER regime, e.g. w ∼ 10⁻⁶". WER is log-normal across cells, with a coefficient of variation of about 0.49 at a 10 ns pulse and about 0.065 at 1 ns. Our default `wer_lognormal_sigma` = 0.5 matches the 10 ns case | Imamura, Arai, Matsumoto, arXiv 2209.13828 (2022) |
| Target for memory products | "typical single bit error rate needed is 1.5 × 10⁻⁷". This is a secondhand number: they cite it from their ref. [1]. They also show that verify-on-write and early write termination save 71–92% of write energy at that target | Zheng, Park, Orshansky, Erez, ISLPED 2013, https://lph.ece.utexas.edu/merez/uploads/MattanErez/islped2013_vew.pdf |

So 10⁻⁴ is a poor or unverified chip, 10⁻⁶ is a good device with proper pulses, and 10⁻⁷ is what a memory product aims for. Raw rates of 10⁻³ to 10⁻¹ (Ray) are what you get before write-verify.

### Write-verify makes errors rarer but more asymmetric

`write_verify_retries` (used with `ber_match=none`) re-writes failed cells, so a raw per-pulse rate p becomes p^(n+1), assuming each pulse is independent. `after_write_verify()` gives the realised rates. **The ratio is raised to the same power.** With one retry, Ray's 0.003 / 0.09 becomes 9 × 10⁻⁶ / 8.1 × 10⁻³, so the ratio goes from 30 to 900. A verified chip therefore sits in our new WER range but at a much larger asymmetry than the current `wer_ratio_grid` (0.01 to 100) covers. This is my own arithmetic; I have not seen it in a paper. Proposal (not changed): extend the ratio grid to 1/1000 and 1000.

### How many flips that is

A 3 × 128 G&CNET has 33,920 weights. With differential encoding, 8-bit weights use 474,880 cells and 14-bit weights use 881,920. That gives the expected flips per chip:

| WER | 8-bit | 14-bit |
|---|---|---|
| 10⁻⁷ | 0.05 | 0.09 |
| 10⁻⁶ | 0.5 | 0.9 |
| 10⁻⁵ | 5 | 9 |
| 10⁻⁴ | 47 | 88 |

At the low end, most chips have **zero** flips, so median misses hide the effect. For 10⁻⁷ and 10⁻⁶, report the **fraction of chips that fail the tolerance**, and use many chips (100 or more).

### Low-rate smoke run (toy data, preliminary)

Setup: `gcnet_refined2.pt`, 14-bit weights, ideal ADC/DAC, no spread or read noise, overwrite programming, ratio 1/100 and 100, asymmetric chips and their symmetric twins, 3 chips per setting, 40 flights on the toy eval set. The error-free 14-bit chip gives a 712k km median miss.

| Realised WER | Flips per chip | Median miss |
|---|---|---|
| 10⁻⁶ | 0–2 | Most chips 0.68–1.5M km. **One chip with a single flip: 14.7M km** |
| 10⁻⁵ | 8–10 | 8 of 12 chips stay at 0.65–5.2M km; 4 chips 12.7–30.6M km |
| 10⁻⁴ | 87–89 | Every chip 35–84M km |

So the failure threshold sits around 10⁻⁶ to 10⁻⁵. It is set by **whether one high-order slice gets hit**, not by the average rate. Three chips per setting is far too few to compare asymmetric with symmetric, so no RQ3 claim yet.

### Fixes that could push the threshold up (one built and measured, the rest proposals)

1. **Write-verify.** This moves the raw 10⁻³–10⁻¹ rates down into the new range (above). It costs write energy and time, not inference time. It is already in the model.
2. **Protecting only the top slices. BUILT AND MEASURED 13 Dec.** An extra verify pass, a redundant
   copy or a parity bit on the k most significant slices only. `protect_top_slices` and
   `protect_factor` in `MTJConfig` scale the write-error rate on those slices, and with
   `ber_match="exact"` the realised flip count is held fixed, so the test is "the same flips, moved
   down the slice stack". 100-chip sweep at 14 bits (jane, `gcnet_big_refined2.pt`, 100 flights per
   chip, frozen 300k scoring; `docs/review/2026-12-13-rq3-protection.md`):
   - WER 10⁻⁵, `overwrite`@1, asymmetric: median chip miss 3.27M → 1.69M → 0.85M → 0.55M km for
     k = 0,1,2,3; pooled arrival rate 6.7 % → 15.4 % → 16.7 % → 22.0 %. The median chip's own arrival
     rate goes 0 % → 8.5 %, against **11.0 % for a chip with no write errors**.
   - Cost: k = 1 protects 7.7 % of the ~882,000 cells and already buys 57 % of the k = 3 arrival
     gain; k = 3 is 23.1 %.
   - One realistic extra verify (top-slice rate ÷ 10, k = 2) captures **94 %** of the ideal k = 2
     gain in median miss (3.27M → 0.99M km vs 0.85M perfect, 15.4 % vs 16.7 % pooled arrivals), so
     there is little to buy by making that verify perfect.
   - WER 10⁻⁶: median miss does not move (most chips carry 0–2 flips); the chips damaged beyond 3×
     clean fall 10 % → 0 % (asymmetric, k = 3). Protection here is single-flip insurance.
   - The symmetric twins improve too (10⁻⁵ mean miss 15.7M → 2.16M km), so the fix works on slice
     *location*, not on error direction; the asym/sym median ratio falls 1.02 → 0.65.
   - It does not by itself make the chip fly: a flip-free 14-bit chip also only arrives on 11 % of
     flights, so quantisation remains the gate. This is the cheapest fix that pays, and it is
     orthogonal to more weight bits / chip-aware training.
3. **Differential encoding.** In the self-test it cancels most of the mean weight shift that a reference column shows. It does not stop a single MSB flip.
4. **Chip-aware training.** The other thread's `hw_refine.py` builds a fresh chip every step. Adding write errors at 10⁻⁵ to that chip could teach the net to tolerate a few flips, as RandBET does for classifiers (Stutz 2104.08323).
5. **Choosing the state mapping and re-fitting the biases** (Part E-3). These are cheap. `exposure()` already counts the cells in the error-prone direction.

## Open points for mema

1. ~~WER range~~: lowered to 10⁻⁷–10⁻⁴ (12 Dec, mema's OK). Open: extend `wer_ratio_grid` to 1/1000–1000 for write-verified chips?
2. **Which chip RQ3 runs on.** If hardware-aware refinement (the other thread) produces a chip-tolerant net, RQ3 should use that net. The float-refined net already fails at 8 bits.
3. **Free fixes not built yet.** Per-slice state mapping (needs a small `mtj.py` change), digital bias re-fit, and column offset subtraction (Part E-3). `exposure()` already gives the numbers needed to pick a state mapping.
4. **MSB protection.** ~~Proposal.~~ **Built 13 Dec** and swept at 100 chips (`protect_top_slices`,
   `protect_factor`; see item 2 above). It pays, but only partially, and only because the top slices
   carry the damage. Open: adopt k = 1 (7.7 % of cells) or k = 3 (23.1 %)? Real hardware cost of the
   extra verify is not modelled here.
