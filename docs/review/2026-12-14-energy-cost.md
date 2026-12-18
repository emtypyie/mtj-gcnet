# What the chip recipe costs, and whether MTJ still makes sense (14 Dec 2026)

Cloud note. This is a back-of-envelope estimate, not a measurement. Every number is either our own arithmetic from the repo's
config (shown) or a source with a link. Treat it as an order-of-magnitude argument for the paper's discussion section.

## The recipe being costed

What the overnight runs say a 0.5%-spread MTJ chip needs to fly 85-100% of flights (key-notes.md):

- per-chip ground calibration (measure every cell to ~0.02%, fine-tune, re-program);
- about 100-400 averaged reads per guidance step (0.5% read noise down to 0.05-0.025%);
- a 13-14 bit input DAC (DAC 12 gives 62-70%, DAC 14 = ideal); a 12-bit ADC is nearly free;
- one calibration per ~5-10 C temperature band, plus a temperature sensor and one digital gain per layer.

## How much work one guidance step is

From the network and `MTJConfig` defaults (3 x 128 hidden, 8-bit weights, differential, 7 magnitude slices, 32 rows per read):

- weights: 34,048; MTJ cells: 476,672 (34,048 x 7 slices x 2 for differential);
- DAC conversions per inference: 390 (one per layer input);
- ADC conversions per read: 8,176 (sum over layers of outputs x 7 slices x row groups);
- guidance runs once per control step = 0.05 TU = **2.9 days** (TU = 58.13 days). The T x 1.10 transfer (~5.9 yr) has about 740 guidance steps in total.

## Energy

ADC energy, using the Walden figure of merit E = FoM x 2^bits. Published designs listed in a course summary of the
Murmann ADC survey span 59-210 fJ per conversion step (2008-2014 designs:
https://personalpages.hs-kempten.de/~vollratj/InEl/2025_14_InEl_FigureMeritSummary.html ; survey data:
https://github.com/bmurmann/ADC-survey). Taking a pessimistic 1 pJ/step for a space-qualified part:

| Reads per step | ADC conversions | 12-bit ADC energy at 0.1 pJ/step | at 1 pJ/step |
|---|---|---|---|
| 1 | 8,176 | 3.3 uJ | 33 uJ |
| 100 | 817,600 | 0.33 mJ | 3.3 mJ |
| 400 | 3.27 M | 1.3 mJ | 13 mJ |

A 14-bit DAC is 390 conversions per inference (held during the repeated reads), so even at 4x the ADC's per-conversion
cost it adds well under 1% of the above.

The same network on a plain digital processor: 34,048 multiply-accumulates. Horowitz (ISSCC 2014) gives about 70 pJ per
instruction for a programmable processor at 45 nm (https://pages.cs.wisc.edu/~markhill/restricted/isscc2014_horowitz_power_scaling.pdf ;
DOI 10.1109/ISSCC.2014.6757323). At a few instructions per MAC that is roughly 2-10 uJ per inference.

**So per guidance step: the MTJ recipe costs about 0.3-13 mJ, the digital baseline about 2-10 uJ.** So the analog chip
with read averaging spends roughly 30-6000x more energy per step than a digital core. But both are tiny for this workload: one inference every
2.9 days, so even 13 mJ is an average power of about 50 nW (13 mJ / 251,000 s). Spacecraft power budgets are watts.

## What this means for the paper

1. **Energy is not the argument for MTJ in this application, and the paper should say so plainly.** Guidance runs so
   rarely that any hardware is energy-free in practice. The recipe's 100-400 reads would erase the usual in-memory-computing
   energy win, but nobody would notice on a spacecraft.
2. **The real case for MTJ here is non-volatility and radiation.** The weights stay stored with power off for the 2.9 days
   between steps (zero standby, instant-on), and MTJ cells themselves tolerate high total dose (Montoya et al., Sci. Rep. 2020;
   He et al., Sci. Rep. 2022 - already in docs/gap-F-aerospace.md). The CMOS periphery (DAC, ADC, sensor) is the weak point
   (Hajisadeghi arXiv 2606.18978), and the recipe adds periphery: a 14-bit DAC and a sensor. That is the honest trade-off.
3. **The expensive part of the recipe is not energy but complexity and writes:**
   - Ground calibration per chip: measuring 476,672 cells to 0.02%. Read time is cheap; the test equipment and
     per-chip fine-tune are the cost.
   - **Temperature bands need re-programming.** Switching band means re-writing up to ~477k cells, and RQ3 says writes have
     errors: at WER 1e-5 that is 4-6 flips, which already drops arrival to 65%. So each band switch needs write-verify, and
     cells wear with each cycle. Storing ~12 band calibrations (0-125 C every 10 C) as 8-bit digital weights is ~400 kB.
   - Cheaper alternative worth stating: **hold the chip at one temperature** with the spacecraft's thermal control
     (a small heater, +-2.5 C), which removes the band switching entirely. Our data say a +-2.5 C window keeps 83-89% arriving
     with 400-read averaging (K6/K7, 4 chips).
4. A 13-14 bit DAC is a real design cost (area, settling time, matching), but at 390 conversions per inference its energy
   doesn't matter here.

## Caveats

- FoM values are from a small listed set of designs, not a space-qualified ADC; real numbers could be 10x worse. The
  conclusion (energy is negligible either way) survives 1000x.
- The digital comparison ignores memory energy (weights in SRAM/MRAM) and the MCU's idle power, which in practice dominates
  both options; a duty-cycled design would power-gate everything between steps.
- No IR drop, no peripheral leakage, no write energy included.
