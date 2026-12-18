"""Paper figure: overview of the verified chip results (15 Dec), six panels with 95% bootstrap CIs.

A calibration at 0.5% spread; B converters after calibration; C read noise after calibration, seed 0 vs seed 1;
D temperature bands (50 C and 100 C); E 0.5% vs 1% spread; F seed 0 vs seed 1.
Every number is read from docs/review/artifacts/margin-chip-aware/*.csv. Each dot = one simulated chip
(100 held-out flights); black = mean with 95% bootstrap CI. Success = final miss < 300,000 km.
Run from code/:  python scripts/39_results_overview.py  ->  docs/paper/figures/results-overview.png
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
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10.5, "axes.titlecolor": INK})


def rd(*names):
    fs = []
    for n in names:
        fs += sorted(glob.glob(str(A / n)))
    assert fs, names
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def sel(d, stage, rn, n_reads=1):
    d = d[(d.stage == stage) & np.isclose(d.read_noise, rn)]
    if "n_reads" in d:
        d = d[d.n_reads == n_reads]
    return d.pct_arrived.to_numpy(float)


def boot(v, seed=0):
    m = np.random.default_rng(seed).choice(v, (20000, len(v))).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def strip(ax, groups, rng=np.random.default_rng(3)):
    """groups: list of (label, values, color)."""
    for i, (lab, v, c) in enumerate(groups):
        v = np.asarray(v, float)
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=20, color=c, alpha=0.7, edgecolor="white", lw=0.7, zorder=3)
        if len(v) >= 2:
            m, lo, hi = boot(v)
            ax.errorbar(i + 0.27, m, yerr=[[m - lo], [hi - m]], fmt="o", color=INK, ms=4.5, capsize=3.5, lw=1.3, zorder=4)
            ax.text(i + 0.27, min(hi + 3, 104), f"{m:.0f}%", ha="center", va="bottom", fontsize=7.8, color=INK)
        ax.text(i, -12, f"n={len(v)}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=7.8)
    ax.set_xlim(-0.55, len(groups) - 0.35)
    ax.set_ylim(-16, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.axhline(95, color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


# ---------------- data
cal = rd("rq_m110_chipfine_005.csv", "rq_m110_chipfine_005_jane.csv", "rq_m110_chipfine_005_cs.csv",
         "rq_m110_chipfine_005_cloud20.csv")
cal_cl = rd("rq_m110_chipfine_005_cloud20.csv")
cal_n05 = rd("rq_m110_chipfine_005_cs.csv", "rq_m110_chipfine_005_cloud20.csv")
lap = rd("rq_m110_chipfine_005.csv")
d14 = rd("rq_m110_chipfine_005_d14a12_jane*.csv", "rq_m110_chipfine_005_d14a12_laptop_c*.csv")
s1 = rd("rq_m110_s1_chipfine_005.csv")
c10 = rd("rq_m110_chipfine_010.csv", "rq_m110_chipfine_010_jane.csv", "cs_m110_chipfine_010_c*.csv")
band50 = rd("cloud_m110_calib_band50_rn025.csv", "cloud_m110_calib_band50_rn025_k2.csv", "jane_m110_calib_band50_rn025*.csv")
band100 = rd("jane_m110_calib_band100_rn025.csv")
s1j = rd("rq_m110_s1_ideal_sigma.csv"); s1j = s1j[s1j.device_sigma != "-"]
s0j = rd("rq_m110_w8_sigma.csv"); s0j = s0j[s0j.device_sigma != "-"]


def judge(d, sigma):
    v = d[np.isclose(d.device_sigma.astype(float), sigma)].pct_arrived.astype(float).to_numpy()
    return v * 100 if v.max() <= 1.0 else v


before = sel(cal, "before", 0.0); after0 = sel(cal, "after", 0.0)
after025 = sel(cal_cl, "after", 0.00025); after05 = sel(cal_n05, "after", 0.0005)
assert len(before) == len(after0) == 20 and len(after025) == 8 and len(after05) == 12
d14_0, d14_05 = sel(d14, "after", 0.0), sel(d14, "after", 0.0005)
assert len(d14_0) == 20 and len(d14_05) == 16

fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=200)
(a, b, c), (d, e, f) = axes

strip(a, [("Before\ncalibration", before, GREY), ("After\nno read noise", after0, BLUE),
          ("After\n0.025% noise", after025, BLUE), ("After\n0.05% noise", after05, BLUE)])
a.set_title("A. Per-chip calibration at 0.5% cell spread", loc="left")
a.set_ylabel("Flights arriving (miss < 300,000 km), %")

strip(b, [("Ideal DAC/ADC\nno noise", after0, BLUE), ("DAC 14 / ADC 12\nno noise", d14_0, ORANGE),
          ("Ideal DAC/ADC\n0.05% noise", after05, BLUE), ("DAC 14 / ADC 12\n0.05% noise", d14_05, ORANGE)])
b.set_title("B. Converters after calibration (0.5% spread)", loc="left")

s1_0, s1_05 = sel(s1, "after", 0.0), sel(s1, "after", 0.0005)
s0_real100 = sel(lap, "after", 0.005, 100)
strip(c, [("Seed 0\nno noise", after0, BLUE), ("Seed 0\n0.025%", after025, BLUE), ("Seed 0\n0.05%", after05, BLUE),
          ("Seed 1\nno noise", s1_0, AQUA), ("Seed 1\n0.05%", s1_05, AQUA)])
c.set_title("C. Read noise after calibration, two training seeds", loc="left")

aft = band50[band50.stage == "after"]
g = []
for t, lab in [(47.5, "50 C band\n-2.5 C, gain fix"), (50.0, "50 C band\ncentre"), (52.5, "50 C band\n+2.5 C, gain fix")]:
    arm = "hot" if t == 50.0 else "comp"
    g.append((lab, aft[(aft.temp_c == t) & (aft.arm == arm)].pct_arrived.to_numpy(float), BLUE))
g.append(("50 C band\n+-2.5 C, no fix", aft[(aft.temp_c != 50.0) & (aft.arm == "hot")].pct_arrived.to_numpy(float), GREY))
a100 = band100[band100.stage == "after"]
g.append(("100 C band\ncentre", a100[(a100.temp_c == 100.0) & (a100.arm == "hot")].pct_arrived.to_numpy(float), ORANGE))
strip(d, g)
d.set_title("D. Temperature: band calibration, 0.025% read noise", loc="left")
d.set_ylabel("Flights arriving (miss < 300,000 km), %")

c10_b, c10_a = sel(c10, "before", 0.0), sel(c10, "after", 0.0)
strip(e, [("0.5% spread\nbefore", before, GREY), ("0.5% spread\nafter", after0, BLUE),
          ("1% spread\nbefore", c10_b, GREY), ("1% spread\nafter", c10_a, ORANGE)])
e.set_title("E. Cell spread 0.5% vs 1% (calibration, no read noise)", loc="left")

s0_ideal, s1_ideal = judge(s0j, 0.0), judge(s1j, 0.0)
s0_unc = before
s1_unc = judge(s1j, 0.005)
s0_cal03 = sel(lap, "after", 0.0)
strip(f, [("Seed 0\nideal chip", s0_ideal, BLUE), ("Seed 1\nideal chip", s1_ideal, AQUA),
          ("Seed 0\n0.5%, uncal.", s0_unc, GREY), ("Seed 1\n0.5%, uncal.", s1_unc, GREY),
          ("Seed 0\ncalibrated*", s0_cal03, BLUE), ("Seed 1\ncalibrated*", s1_0, AQUA)])
f.set_title("F. Two training seeds side by side", loc="left")
f.text(0.0, -0.2, "* same chips 0-3, no read noise", transform=f.transAxes, fontsize=7.5, color=INK2)

fig.suptitle("Closed-loop results on simulated MTJ chips (each dot = one chip, 100 flights; black = mean with 95% bootstrap CI)",
             x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.01, 1, 0.96))
fig.savefig(OUT / "results-overview.png")

summary = {
    "A": [boot(v)[0] for v in (before, after0, after025, after05)],
    "B": [boot(v)[0] for v in (d14_0, d14_05)],
    "C_seed1": [s1_0.mean(), s1_05.mean()], "D": [boot(x[1])[0] for x in g], "E_1pct": [c10_b.mean(), c10_a.mean(), len(c10_a)],
    "F": [s0_ideal.mean(), s1_ideal.mean(), s1_unc.mean(), s0_cal03.mean()], "s0_real100": s0_real100.tolist(),
}
for k, v in summary.items():
    print(k, np.round(v, 1))
