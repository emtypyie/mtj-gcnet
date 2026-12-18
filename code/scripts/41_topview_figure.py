"""Paper figure: top view of all 100 held-out flights per setup on one 0.5%-spread chip (#13), plus the miss of each.

Reuses the flights cached by scripts/35_trajectory_figure.py (runs/big_m110/traj35.npz; run 35 first if it is missing).
Panels 1-5: rotating-frame top view (x-y, AU), each flight coloured by whether it arrived (miss < 300,000 km), inset =
final positions around the target (dashed circle = 300,000 km). Panel 6: miss of every flight, log scale.
Run from code/:  python scripts/41_topview_figure.py  ->  docs/paper/figures/trajectory-topview.png
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import CODE, run_dir
from gcnet import dynamics as D

TOL = 300_000.0
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/paper/figures"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OK, BAD = "#257de0", "#dc3c3d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "axes.titlecolor": INK})

rd = run_dir("big_m110")
z = np.load(os.path.join(rd, "traj35.npz"), allow_pickle=True)
names, paths, misses = [str(n) for n in z["names"]], z["paths"], z["miss"]
ev = np.load(os.path.join(rd, "data_eval.npz"))
expert = ev["states"][500:600]
tgt = np.asarray(D.X_TARGET)[:3]
KM = D.AU / 1e3
titles = ["Ideal 8-bit chip", "0.5% spread, not calibrated", "0.5% spread, calibrated",
          "Calibrated + 0.05% read noise\n(100 averaged reads)", "Calibrated, chip 5 C warmer,\nno correction"]

allxy = paths[:, :, :, :2].reshape(-1, 2)
pad = 0.15
XL = (allxy[:, 0].min() - pad, allxy[:, 0].max() + pad); YL = (allxy[:, 1].min() - pad, allxy[:, 1].max() + pad)
fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.6), dpi=200)
for i, ax in enumerate(axes.flat[:5]):
    P, miss = paths[i], misses[i]
    arr = miss < TOL
    for k in np.argsort(~arr):                     # draw misses on top
        ax.plot(P[k, :, 0], P[k, :, 1], lw=0.6, alpha=0.35, color=OK if arr[k] else BAD)
    ax.plot(expert[0, :, 0], expert[0, :, 1], ls=":", color=INK, lw=1.0)
    ax.scatter(0, 0, s=70, color="#f2a600", edgecolor=INK, lw=0.5, zorder=4)
    ax.scatter(*tgt[:2], marker="*", s=150, color=INK, zorder=5)
    ax.scatter(P[:, 0, 0], P[:, 0, 1], s=5, color=INK2, zorder=4)
    ax.set_aspect("equal"); ax.grid(color=GRID, lw=0.6)
    ax.set_xlim(XL); ax.set_ylim(YL)
    ax.set_xlabel("x (AU, rotating frame)"); ax.set_ylabel("y (AU)")
    ax.set_title(f"{titles[i]}\n{100*arr.mean():.0f}% arrive, median miss {np.median(miss)/1e3:,.0f}k km", loc="left")
    # inset: final positions around target
    ins = ax.inset_axes([0.13, 0.42, 0.34, 0.34])
    dx, dy = (P[:, -1, 0] - tgt[0]) * KM / 1e6, (P[:, -1, 1] - tgt[1]) * KM / 1e6
    lim = 1.5
    m = (np.abs(dx) < lim) & (np.abs(dy) < lim)
    ins.scatter(dx[m], dy[m], s=6, color=np.where(arr[m], OK, BAD), edgecolor="none")
    ins.add_patch(plt.Circle((0, 0), TOL / 1e6, fill=False, color=INK, lw=0.9, ls="--"))
    ins.scatter(0, 0, marker="*", s=40, color=INK)
    ins.set_xlim(-lim, lim); ins.set_ylim(-lim, lim); ins.set_aspect("equal")
    ins.set_xticks([-1, 0, 1]); ins.set_yticks([-1, 0, 1]); ins.tick_params(labelsize=6)
    ins.set_facecolor("#fbfbfb")
    ins.set_title("end point vs target, million km" if m.sum() else "all end points > 1.5 million km away", fontsize=6.5, color=INK2, pad=2)

# miss strip
ax = axes.flat[5]
rng = np.random.default_rng(0)
short = ["Ideal", "Not\ncalibrated", "Calibrated", "Calibrated\n+ read noise", "Calibrated\n+5 C"]
for i, miss in enumerate(misses):
    arr = miss < TOL
    ax.scatter(i + rng.uniform(-0.2, 0.2, len(miss)), miss, s=9, alpha=0.7, color=np.where(arr, OK, BAD), edgecolor="none")
    ax.plot([i - 0.3, i + 0.3], [np.median(miss)] * 2, color=INK, lw=2)
ax.set_yscale("log"); ax.axhline(TOL, color=INK, lw=1, ls="--")
ax.text(4.45, TOL * 0.62, "300,000 km", ha="right", fontsize=8, color=INK2)
ax.set_xticks(range(5), short, fontsize=8); ax.set_ylabel("final miss, km (log scale)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Miss of every flight (black bar = median)", loc="left")

fig.suptitle("Top view of 100 held-out flights on one simulated MTJ chip (#13, 0.5% cell spread)\n"
             "blue = arrived (< 300,000 km), red = missed, dotted = optimal path, star = target, yellow = Sun",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "trajectory-topview.png")
for n, m in zip(names, misses):
    print(f"{n}: {100*np.mean(m < TOL):.0f}% arrive, median {np.median(m)/1e3:,.0f}k km")
