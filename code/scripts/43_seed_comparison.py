"""Paper figure: the three training seeds of the margin net on the same chip simulator (16 Dec 2026).

A calibration at 0.5% spread vs read noise; B DAC 14 / ADC 12 after calibration; C 50 C band calibration
(0.025% read noise) at 47.5 / 50 / 52.5 C; D the same six chips (20-25) at 0.05% read noise for each seed.
Every number is read from docs/review/artifacts/margin-chip-aware/*.csv (partial files excluded).
Each dot = one simulated chip (100 held-out flights); black = mean with 95% bootstrap CI over chips.
Success = final miss < 300,000 km.
Run from code/:  python scripts/43_seed_comparison.py  ->  docs/paper/figures/seed-comparison.png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "docs/review/artifacts/margin-chip-aware"
OUT = ROOT / "docs/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEED_COL = {0: "#257de0", 1: "#00b894", 2: "#f47230"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10.5, "axes.titlecolor": INK})


def rd(*patterns):
    fs = sorted({f for p in patterns for f in glob.glob(str(A / p)) if "PARTIAL" not in f})
    assert fs, patterns
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    keys = [k for k in ("chip", "stage", "read_noise", "temp_c", "arm", "n_reads") if k in d]
    assert not d.duplicated(keys).any(), f"duplicate rows in {patterns}"
    return d


def sel(d, rn):
    d = d[(d.stage == "after") & np.isclose(d.read_noise, rn)]
    if "n_reads" in d:
        d = d[d.n_reads == 1]
    return d.set_index("chip").pct_arrived.astype(float)


def boot(v, seed=0):
    m = np.random.default_rng(seed).choice(v, (20000, len(v))).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def strip(ax, x, v, color, rng=np.random.default_rng(3)):
    v = np.asarray(v, float)
    ax.scatter(x - 0.06 + rng.uniform(-0.055, 0.055, len(v)), v, s=14, color=color, alpha=0.75, edgecolor="white", lw=0.5, zorder=3)
    m, lo, hi = boot(v)
    ax.errorbar(x + 0.1, m, yerr=[[m - lo], [hi - m]], fmt="o", color=INK, ms=3.5, capsize=2.5, lw=1.1, zorder=4)
    ax.text(x + 0.1, min(hi + 2.5, 105), f"{m:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.text(x, -10, f"n={len(v)}", ha="center", fontsize=6.8, color=INK2)


G = 1.35   # spacing between groups; seeds sit at -0.42 / 0 / +0.42 inside a group


def pos(i, s):
    return i * G + (s - 1) * 0.42


def frame(ax, labels):
    ax.set_xticks([i * G for i in range(len(labels))], labels, fontsize=8.2)
    ax.set_ylim(-14, 110); ax.set_yticks(range(0, 101, 20))
    ax.axhline(95, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


# ---------------- data (file lists = the verified pools in docs/paper/key-notes.md)
cal = {0: rd("rq_m110_chipfine_005.csv", "rq_m110_chipfine_005_jane.csv", "rq_m110_chipfine_005_cs.csv",
             "rq_m110_chipfine_005_cloud20.csv", "cs_m110_chipfine_005_c*.csv", "rq_m110_chipfine_005_l_c*.csv"),
       1: rd("rq_m110_s1_chipfine_005.csv", "rq_m110_s1_chipfine_005_b.csv", "cs_m110_s1_chipfine_005_c*.csv",
             "rq_m110_s1_chipfine_005_j_c*.csv"),
       2: rd("rq_m110_s2_chipfine_005_c*.csv", "rq_m110_s2_chipfine_005_j_c*.csv", "rq_m110_s2_chipfine_005_l_c*.csv")}
d14 = {0: rd("rq_m110_chipfine_005_d14a12_jane*.csv", "rq_m110_chipfine_005_d14a12_laptop_c*.csv"),
       1: rd("rq_m110_s1_chipfine_005_d14a12.csv", "rq_m110_s1_chipfine_005_d14a12_j_c*.csv", "rq_m110_s1_chipfine_005_d14a12_l_c*.csv"),
       2: rd("rq_m110_s2_chipfine_005_d14a12_c*.csv", "rq_m110_s2_chipfine_005_d14a12_j_c*.csv", "rq_m110_s2_chipfine_005_d14a12_l_c*.csv")}
band = {0: rd("cloud_m110_calib_band50_rn025.csv", "cloud_m110_calib_band50_rn025_k2.csv", "jane_m110_calib_band50_rn025*.csv"),
        1: rd("jane_m110_s1_calib_band50_rn025_c*.csv"),
        2: rd("jane_m110_s2_calib_band50_rn025_c*.csv")}

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.4), dpi=200)
(a, b), (c, d) = axes
off = {0: -0.27, 1: 0.0, 2: 0.27}
W = 0.27

# A: calibration vs read noise
for i, rn in enumerate([0.0, 0.00025, 0.0005]):
    for s in (0, 1, 2):
        v = sel(cal[s], rn)
        if len(v) >= 2:
            strip(a, pos(i, s), v, SEED_COL[s])
frame(a, ["no read noise", "0.025% read noise", "0.05% read noise"])
a.set_title("A. Per-chip calibration at 0.5% cell spread (ideal DAC/ADC)", loc="left")
a.set_ylabel("Flights arriving (miss < 300,000 km), %")

# B: DAC 14 / ADC 12
for i, rn in enumerate([0.0, 0.0005]):
    for s in (0, 1, 2):
        strip(b, pos(i, s), sel(d14[s], rn), SEED_COL[s])
frame(b, ["DAC 14 / ADC 12\nno read noise", "DAC 14 / ADC 12\n0.05% read noise"])
b.set_xlim(-0.75, G + 0.75)
b.set_title("B. Realistic converters after calibration", loc="left")

# C: 50 C band (gain fix off-centre), 0.025% read noise
for i, t in enumerate([47.5, 50.0, 52.5]):
    for s in (0, 1, 2):
        aft = band[s][band[s].stage == "after"]
        arm = "hot" if t == 50.0 else "comp"
        v = aft[(aft.temp_c == t) & (aft.arm == arm)].pct_arrived.astype(float)
        strip(c, pos(i, s), v, SEED_COL[s])
frame(c, ["47.5 C\n(sensor + gain fix)", "50 C\n(calibration temperature)", "52.5 C\n(sensor + gain fix)"])
c.set_title("C. Calibrated at 50 C, flown at 50 +- 2.5 C (0.025% read noise)", loc="left")
c.set_ylabel("Flights arriving (miss < 300,000 km), %")

# D: same chips, three seeds
chips = [20, 21, 22, 23, 24, 25]
vals = {s: sel(cal[s], 0.0005).reindex(chips) for s in (0, 1, 2)}
assert all(v.notna().all() for v in vals.values())
for ch in chips:
    ys = [vals[s][ch] for s in (0, 1, 2)]
    d.plot([0, 1, 2], ys, color="#bdbdbd", lw=1, zorder=2)
for s in (0, 1, 2):
    d.scatter([s] * len(chips), vals[s].values, s=28, color=SEED_COL[s], edgecolor="white", lw=0.7, zorder=3)
    d.text(s, -10, f"mean {vals[s].mean():.0f}%", ha="center", fontsize=7.5, color=INK)
frame(d, ["Seed 0", "Seed 1", "Seed 2"])
d.set_xticks([0, 1, 2], ["Seed 0", "Seed 1", "Seed 2"])
d.set_xlim(-0.5, 2.5)
d.set_title("D. Same six chips (20-25), 0.05% read noise (one line per chip)", loc="left")

handles = [plt.Line2D([], [], marker="o", ls="", color=SEED_COL[s], label=f"Seed {s}") for s in (0, 1, 2)]
handles.append(plt.Line2D([], [], marker="o", ls="", color=INK, label="mean, 95% bootstrap CI over chips"))
handles.append(plt.Line2D([], [], ls=(0, (4, 3)), color=INK2, label="95% line"))
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.955), fontsize=8.5)
fig.suptitle("Three training seeds of the margin net on simulated MTJ chips (each dot = one chip, 100 flights)",
             fontsize=12, fontweight="bold", color=INK, y=0.995)
nb = " / ".join(str(band[s].chip.nunique()) for s in (0, 1, 2)) + " chips"
fig.text(0.5, 0.005, "All chips are at 0% arriving before calibration. Seeds share the warm start (BC split, shuffle and "
         "refine batches differ). Band: 50 C pools " + nb + ".", ha="center", fontsize=7.8, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.94))
fig.savefig(OUT / "seed-comparison.png")
for s in (0, 1, 2):
    print(f"seed {s}: cal n={len(sel(cal[s], 0.0))} rn0 {sel(cal[s], 0.0).mean():.1f} rn05 n={len(sel(cal[s], 0.0005))} "
          f"{sel(cal[s], 0.0005).mean():.1f} | d14 n={len(sel(d14[s], 0.0))} {sel(d14[s], 0.0).mean():.1f} / "
          f"{sel(d14[s], 0.0005).mean():.1f}")
print("saved", OUT / "seed-comparison.png")
