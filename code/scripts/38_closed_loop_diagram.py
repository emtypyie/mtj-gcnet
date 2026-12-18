"""Diagram of the closed-loop flight simulation used to judge every chip (paper figure).

Values come from docs/gap-F-reference.md / gcnet/config.py: rotating-frame low-thrust transfer to a 1.3 AU target
(Origer & Izzo 2404.16908), RK4 dt 0.01 TU (0.58 d), zero-order hold every 0.05 TU (2.9 d), thrust 0.1 mm/s^2,
10% time margin (throttle cap 0.883), success = final miss < 300,000 km, chip score = % of 100 held-out flights.
Writes docs/paper/figures/closed-loop-diagram.png.  Run from code/:  python scripts/38_closed_loop_diagram.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/paper/figures"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2 = "#191919", "#666666"
BLUE_F, BLUE_E = "#cce3fd", "#1b64be"
GRN_F, GRN_E = "#d2f3e9", "#00785f"
GRY_F, GRY_E = "#f1f1f1", "#8a8a8a"
RED_F, RED_E = "#fbdada", "#b83232"

fig, ax = plt.subplots(figsize=(13, 7.4), dpi=200)
ax.set_xlim(0, 13); ax.set_ylim(0, 7.4); ax.axis("off")


def box(x, y, w, h, title, sub="", fc=GRY_F, ec=GRY_E, fs=9.5, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4, ls=ls))
    n = sub.count("\n") + 1 if sub else 0
    top = y + h / 2 + (0.26 + 0.19 * n) / 2
    ax.text(x + w / 2, top - 0.11 if sub else y + h / 2, title, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold")
    if sub:
        ax.text(x + w / 2, top - 0.26, sub, ha="center", va="top", fontsize=7.6, color=INK2, linespacing=1.25)


def arrow(x0, y0, x1, y1, color=INK2, ls="-", rad=0.0, lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=lw, color=color,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}"))


ax.text(0.2, 7.15, "Closed-loop evaluation: every chip is judged by flying the whole transfer", fontsize=12.5,
        fontweight="bold", color=INK, va="center")
ax.text(0.2, 6.82, "Blue: the network on a simulated MTJ chip.  Grey: spacecraft dynamics.  Green: how a chip is scored.",
        fontsize=8.5, color=INK2, va="center")

# start
box(0.2, 4.5, 1.9, 1.3, "Start state", "100 held-out starts\nper chip (asteroid\nbelt, perturbed)")
arrow(2.1, 5.15, 2.6, 5.15)

# loop frame
ax.add_patch(FancyBboxPatch((2.5, 2.55), 8.0, 3.95, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="#fcfcfc", ec=GRY_E, lw=1.0, ls=(0, (5, 3))))
ax.text(2.65, 6.3, "Repeated every 2.9 days until the transfer time is up (about 740 times)", fontsize=9, fontweight="bold",
        color=INK, va="center")

box(2.7, 4.6, 1.75, 1.15, "Spacecraft state", "position, velocity\n(rotating frame)")
# chip
ax.add_patch(FancyBboxPatch((4.85, 4.25), 3.95, 1.85, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="#f4f9ff", ec=BLUE_E, lw=1.4))
ax.text(6.82, 5.92, "G&CNET on a simulated MTJ chip", fontsize=9.5, fontweight="bold", color=INK, ha="center", va="center")
box(4.98, 4.4, 1.12, 1.25, "DAC", "input bits", fc=BLUE_F, ec=BLUE_E, fs=9)
box(6.24, 4.4, 1.2, 1.25, "Crossbar", "spread, TMR(T),\nwrite errors", fc=BLUE_F, ec=BLUE_E, fs=9)
box(7.58, 4.4, 1.12, 1.25, "ADC", "read noise,\naveraging", fc=BLUE_F, ec=BLUE_E, fs=9)
arrow(6.1, 5.02, 6.24, 5.02, color=BLUE_E); arrow(7.44, 5.02, 7.58, 5.02, color=BLUE_E)
arrow(4.45, 5.17, 4.98, 5.02)

box(9.05, 4.6, 1.3, 1.15, "Thrust", "direction +\nthrottle")
arrow(8.8, 5.17, 9.05, 5.17)

box(5.2, 2.75, 3.4, 1.15, "Propagate dynamics", "gravity + frame forces + thrust\nRK4, 0.58-day steps, thrust held")
arrow(9.7, 4.6, 8.6, 3.35, rad=-0.25)
arrow(5.2, 3.35, 3.55, 4.6, rad=-0.25)

# scoring
box(10.9, 4.5, 1.9, 1.3, "Final miss", "distance to target\nat T x 1.10", fc=GRN_F, ec=GRN_E)
arrow(10.5, 5.15, 10.9, 5.15, color=GRN_E)
box(10.9, 2.75, 1.9, 1.3, "Arrived?", "miss < 300,000 km", fc=GRN_F, ec=GRN_E)
arrow(11.85, 4.5, 11.85, 4.05, color=GRN_E)
box(10.9, 0.95, 1.9, 1.3, "Chip score", "% of the 100 flights\nthat arrived", fc=GRN_F, ec=GRN_E)
arrow(11.85, 2.75, 11.85, 2.25, color=GRN_E)

# open-loop comparison
box(0.2, 0.75, 4.6, 1.5, "Open-loop check (what earlier work scored)",
    "per-prediction error vs the optimal thrust on fixed states;\n"
    "no flight, so errors never add up. It ranks hardware setups\n"
    "(Spearman 0.89) but does not predict which flights arrive", fc=RED_F, ec=RED_E, fs=9)
box(5.2, 0.75, 5.3, 1.5, "Task and limits", "low-thrust transfer to a 1.3 AU target, constant 0.1 mm/s2 thrust;\n"
    "10% time margin (throttle cap 0.883); network called every 2.9 days;\n"
    "chip flaws are fixed per chip, read noise is drawn on every call")

fig.savefig(FIG / "closed-loop-diagram.png", bbox_inches="tight")
print("ok")
