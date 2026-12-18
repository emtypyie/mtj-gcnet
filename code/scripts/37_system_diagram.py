"""Block diagram + resource table of the proposed MTJ guidance chip (paper figure; not a circuit layout).

Every count is computed from the network (MarginNet 6 -> 3x128 -> 4) and MTJConfig (8-bit weights, 7 magnitude
slices, differential pairs, 32 rows per read). Recipe settings (14-bit DAC, 12-bit ADC, 100-400 reads, 5 C bands,
top-2-slice write-verify) are the ones the calibration runs support (docs/paper/key-notes.md).
Writes docs/paper/figures/system-diagram.png and docs/paper/system-resources.md.
Run from code/:  python scripts/37_system_diagram.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import _common  # noqa: F401  (puts code/ on sys.path)
from gcnet.config import MTJConfig

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/paper/figures"
FIG.mkdir(parents=True, exist_ok=True)

cfg = MTJConfig()
SLICES = 7                       # magnitude slices for 8-bit signed weights (sign handled by the differential pair)
ROWS = cfg.rows_per_read
LAYERS = [(6, 128), (128, 128), (128, 128), (128, 4)]
READS = (100, 400)
DAC_BITS, ADC_BITS = 14, 12
PROTECT = 2                      # top slices with write-verify
BAND_C, T_RANGE = 5, (0, 125)
STEP_DAYS, N_STEPS = 2.9, 740

rows = []
for i, (n_in, n_out) in enumerate(LAYERS, 1):
    w = n_in * n_out
    cells = w * SLICES * 2
    groups = math.ceil(n_in / ROWS)
    adc = n_out * SLICES * groups
    rows.append(dict(layer=f"L{i}", shape=f"{n_in} x {n_out}", weights=w, cells=cells, groups=groups,
                     dac=n_in, adc=adc, protected=w * PROTECT * 2))
tot = {k: sum(r[k] for r in rows) for k in ("weights", "cells", "dac", "adc", "protected")}
assert tot["weights"] == 34048 and tot["cells"] == 476672 and tot["adc"] == 8176 and tot["dac"] == 390, tot
n_bands = (T_RANGE[1] - T_RANGE[0]) // BAND_C
band_kb = tot["weights"] / 1024          # one 8-bit weight set per band

# ------------------------------------------------------------------ table
md = [
    "# Proposed MTJ guidance chip: resource table",
    "",
    "Made by `code/scripts/37_system_diagram.py` (counts computed from the network and `MTJConfig`). Block-level only;",
    "the circuit and PCB are future work. Energy per step is in `docs/review/2026-12-14-energy-cost.md`.",
    "",
    "## Per layer",
    "",
    "| Layer | Shape | Weights | MTJ cells (7 slices x 2) | Row groups (32 rows/read) | DAC inputs | ADC conversions per read | Cells under write-verify (top 2 slices) |",
    "|---|---|---|---|---|---|---|---|",
]
for r in rows:
    md.append(f"| {r['layer']} | {r['shape']} | {r['weights']:,} | {r['cells']:,} | {r['groups']} | {r['dac']} | {r['adc']:,} | {r['protected']:,} |")
md.append(f"| **Total** | | **{tot['weights']:,}** | **{tot['cells']:,}** | | **{tot['dac']}** | **{tot['adc']:,}** | **{tot['protected']:,}** |")
md += [
    "",
    "## Per guidance step and per mission",
    "",
    "| Item | Value | Note |",
    "|---|---|---|",
    f"| Guidance rate | one inference every {STEP_DAYS} days | control step 0.05 TU; about {N_STEPS} steps for the T x 1.10 transfer |",
    f"| DAC | {DAC_BITS}-bit, {tot['dac']} conversions per inference | held during repeated reads; 12-bit drops arrival to ~62% |",
    f"| ADC | {ADC_BITS}-bit, {tot['adc']:,} conversions per read | costs ~6 points vs ideal (90.8% vs 97.75%, 20 chips) |",
    f"| Read averaging | {READS[0]}-{READS[1]} reads per inference | {READS[0]*tot['adc']/1e6:.2f}-{READS[1]*tot['adc']/1e6:.2f} M ADC conversions per inference; 0.5% read noise -> 0.05-0.025% |",
    f"| Energy per inference | ~0.3-13 mJ | ADC-dominated; ~50 nW average at one step per {STEP_DAYS} days |",
    f"| Temperature sensor + gain | 1 sensor, {len(LAYERS)} digital gains | corrects +-2.5 C inside a band (0% without it) |",
    f"| Calibration bands | {n_bands} bands of {BAND_C} C over {T_RANGE[0]}-{T_RANGE[1]} C | ~{band_kb:.0f} kB per band (8-bit weights), ~{n_bands*band_kb:.0f} kB total; or hold one band with a heater |",
    f"| Band switch | re-write up to {tot['cells']:,} cells | write-verify on the top {PROTECT} slices ({tot['protected']:,} cells); WER 1e-5 unprotected = 65% |",
    "",
    "## One-time ground calibration per chip",
    "",
    "| Step | Work | Our simulation cost |",
    "|---|---|---|",
    f"| Measure cells | {tot['cells']:,} conductances to ~0.02% | 0.02% measurement error costs ~1 point |",
    "| Fine-tune | 300 straight-through-estimator steps against the measured chip | ~11 min on 4 CPU threads (exact simulator) |",
    f"| Re-program | up to {tot['cells']:,} writes, top {PROTECT} slices write-verified | per band if bands are used |",
    "",
    "## What each block buys (0.5% spread, verified)",
    "",
    "| Block | Without | With |",
    "|---|---|---|",
    "| Per-chip calibration | 4% arrive (20 chips) | 97.75% (CI 94.7-99.7) |",
    "| Read averaging (0.5% noise) | 1 read: 0% | 100 reads 81.7%, 400 reads 95.9% |",
    "| 14-bit DAC (vs 12-bit) | 62.5% (4 chips) | 90.8% (20 chips, with 12-bit ADC) |",
    "| Temperature gain fix (+-2.5 C) | 0% | 91.6-94.9% (18 chips, 0.025% noise) |",
    "| Top-slice write-verify (WER 1e-5) | 65% | 84% |",
    "",
    "Caveat: hot operation is weaker. At a 100 C band with 0.025% read noise only 2 of 4 chips work (mean 41%).",
]
(ROOT / "docs/paper/system-resources.md").write_text("\n".join(md) + "\n")

# ------------------------------------------------------------------ diagram
INK, INK2 = "#191919", "#666666"
BLUE_F, BLUE_E = "#cce3fd", "#1b64be"
ORG_F, ORG_E = "#fde3d3", "#c4541c"
GRN_F, GRN_E = "#d2f3e9", "#00785f"
GRY_F, GRY_E = "#f1f1f1", "#8a8a8a"

fig, ax = plt.subplots(figsize=(13, 7.8), dpi=200)
ax.set_xlim(0, 13); ax.set_ylim(0, 7.8); ax.axis("off")


def box(x, y, w, h, title, sub="", fc=GRY_F, ec=GRY_E, fs=9.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4, ls=ls))
    n = sub.count("\n") + 1 if sub else 0
    block = 0.26 + 0.19 * n
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top - 0.11 if sub else y + h / 2, title, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold")
    if sub:
        ax.text(x + w / 2, top - 0.26, sub, ha="center", va="top", fontsize=7.6, color=INK2, linespacing=1.25)


def arrow(x0, y0, x1, y1, color=INK2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}"))


# inputs / outputs
box(0.2, 3.7, 1.5, 0.9, "Navigation state", "6 numbers\n(position, velocity)")
box(11.4, 3.7, 1.4, 0.9, "Thrust command", "direction +\nthrottle")

# digital controller band
box(2.1, 5.55, 8.9, 1.25, "", fc="#fafafa", ec=GRY_E)
ax.text(2.25, 6.62, "Digital controller (MCU)", fontsize=9.5, fontweight="bold", color=INK, va="center")
box(2.3, 5.7, 2.0, 0.75, "Input scaling", "normalise state")
box(4.5, 5.7, 2.1, 0.75, "Read averaging", f"mean of {READS[0]}-{READS[1]} reads")
box(6.8, 5.7, 2.0, 0.75, "Softplus + bias", "between layers")
box(9.0, 5.7, 1.85, 0.75, "Gain per layer", "from temp. sensor", fc=ORG_F, ec=ORG_E)

# analog chain
box(2.3, 3.55, 1.6, 1.2, f"{DAC_BITS}-bit DACs", f"{tot['dac']} inputs\nper inference", fc=BLUE_F, ec=BLUE_E)
tile_x = 4.3
for i, r in enumerate(rows):
    box(tile_x + i * 1.32, 3.4, 1.2, 1.5, f"Tile {r['layer']}", f"{r['shape']}\n{r['cells']:,} cells\n7 slices x 2", fc=BLUE_F, ec=BLUE_E, fs=9)
box(9.7, 3.55, 1.45, 1.2, f"{ADC_BITS}-bit ADCs", f"{tot['adc']:,} conv.\nper read", fc=BLUE_F, ec=BLUE_E)
ax.text(tile_x + 2.6, 3.17, f"MTJ crossbar tiles: {tot['cells']:,} cells, differential pairs, {ROWS} rows per read",
        ha="center", fontsize=7.4, color=INK2)

arrow(0.95, 4.6, 2.3, 6.0, rad=-0.2)                      # state -> input scaling
arrow(3.3, 5.7, 3.1, 4.75)                                 # input scaling -> DAC
arrow(3.9, 4.15, 4.3, 4.15)
arrow(9.55, 4.15, 9.7, 4.15)
arrow(10.4, 4.75, 5.55, 5.7, rad=0.15)                     # ADC -> averaging
arrow(6.6, 6.07, 6.8, 6.07)
arrow(8.8, 6.07, 9.0, 6.07)
arrow(9.6, 5.7, 3.7, 4.75, rad=0.12, color=BLUE_E)        # back to DAC for next layer
ax.text(6.0, 5.0, "next layer", fontsize=7.6, color=BLUE_E, rotation=8)
arrow(10.85, 5.85, 12.1, 4.6, color=INK2, rad=-0.2)        # last layer -> thrust
# temperature sensor
box(11.3, 5.75, 1.5, 0.7, "Temp. sensor", "selects band", fc=ORG_F, ec=ORG_E)
arrow(11.3, 6.1, 10.85, 6.1, color=ORG_E)

# ground / band calibration (offline) loop
box(2.1, 0.35, 8.9, 2.15, "", fc="#fbfffd", ec=GRN_E, ls="--")
ax.text(6.55, 0.6, "Per-chip calibration (on the ground, and once per 5 C band)", fontsize=9.5, fontweight="bold", color=GRN_E, va="center", ha="center")
box(2.4, 0.95, 2.3, 1.3, "1. Measure cells", f"{tot['cells']:,} conductances\nto ~0.02%", fc=GRN_F, ec=GRN_E)
box(5.1, 0.95, 2.6, 1.3, "2. Fine-tune net", "300 STE steps against\nthe measured chip", fc=GRN_F, ec=GRN_E)
box(8.1, 0.95, 2.7, 1.3, "3. Re-program", f"write-verify on top {PROTECT} slices\n({tot['protected']:,} cells)", fc=GRN_F, ec=GRN_E)
arrow(4.7, 1.6, 5.1, 1.6, color=GRN_E)
arrow(7.7, 1.6, 8.1, 1.6, color=GRN_E)
arrow(4.6, 3.4, 3.55, 2.25, color=GRN_E, ls="--", rad=0.1)
arrow(9.45, 2.25, 9.2, 3.4, color=GRN_E, ls="--", rad=0.1)
box(11.3, 0.95, 1.5, 1.3, "Band store", f"{n_bands} x {band_kb:.0f} kB\n8-bit weights\n(or a heater)", fc=ORG_F, ec=ORG_E)
arrow(11.3, 1.6, 10.8, 1.6, color=ORG_E)

ax.text(0.2, 7.55, "Proposed MTJ guidance chip (block level)", fontsize=12.5, fontweight="bold", color=INK, va="center")
ax.text(0.2, 7.22, "Blue: analog compute path.  Orange: temperature handling.  Green: calibration loop.",
        fontsize=8.5, color=INK2, va="center")
fig.savefig(FIG / "system-diagram.png", bbox_inches="tight")
print("ok", tot, n_bands, round(band_kb, 1))
