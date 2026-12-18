"""Paper figure: line charts comparing setups (15 Dec verified data).

A arrivals vs cell spread (uncalibrated vs calibrated); B vs read noise after calibration (ideal converters, DAC14/ADC12,
seed 1); C vs DAC bits after calibration (ADC 12 bit); D vs temperature offset from the calibration point.
Points = mean over chips, error bars = 95% bootstrap CI (shown when >= 4 chips). Data: docs/review/artifacts/margin-chip-aware.
Run from code/:  python scripts/40_line_charts.py  ->  docs/paper/figures/line-charts.png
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

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY, MAG = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#6a4ce2"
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


def stat(v):
    v = np.asarray(v, float)
    if len(v) < 4:
        return v.mean(), np.nan, np.nan, len(v)
    m = np.random.default_rng(0).choice(v, (20000, len(v))).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(v)


def line(ax, xs, vals, label, color, marker="o", ls="-"):
    st = [stat(v) for v in vals]
    m = np.array([s[0] for s in st]); lo = np.array([s[1] for s in st]); hi = np.array([s[2] for s in st])
    ax.plot(xs, m, ls=ls, marker=marker, color=color, lw=2, ms=6, label=label, zorder=3)
    ok = ~np.isnan(lo)
    if ok.any():
        ax.errorbar(np.asarray(xs)[ok], m[ok], yerr=[m[ok] - lo[ok], hi[ok] - m[ok]], fmt="none", ecolor=color,
                    capsize=3, lw=1.1, zorder=2)
    return st


def style(ax, xlabel):
    ax.set_ylim(-4, 104); ax.set_yticks([0, 25, 50, 75, 100])
    ax.axhline(95, color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.legend(frameon=False, fontsize=8, loc="best")


fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), dpi=200)
(a, b), (c, d) = axes
report = {}

# ---- A: spread
sc = rd("cloud_m110_spreadcurve.csv"); sc = sc[sc.device_sigma != "-"].copy()
sc["s"] = sc.device_sigma.astype(float) * 100
sig_u = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
report["A_uncal"] = line(a, sig_u, [sc[np.isclose(sc.s, s)].pct_arrived.to_numpy(float) * 100 for s in sig_u],
                         "Uncalibrated (10 chips per point)", GREY, "s", "--")
c02 = rd("rq_m110_chipfine_002_jane.csv")
c05 = rd("rq_m110_chipfine_005.csv", "rq_m110_chipfine_005_jane.csv", "rq_m110_chipfine_005_cs.csv", "rq_m110_chipfine_005_cloud20.csv")
c10 = rd("rq_m110_chipfine_010.csv", "rq_m110_chipfine_010_jane.csv", "cs_m110_chipfine_010_c*.csv")
report["A_cal"] = line(a, [0.2, 0.5, 1.0], [sel(c02, "after", 0.0), sel(c05, "after", 0.0), sel(c10, "after", 0.0)],
                       "Calibrated per chip (4 / 20 / 12 chips)", BLUE)
a.set_xscale("log"); a.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1"])
a.set_title("A. Cell-to-cell spread: calibration moves the wall ~25x", loc="left")
a.set_ylabel("Flights arriving (miss < 300,000 km), %")
style(a, "Cell spread sigma, % (log scale)")

# ---- B: read noise after calibration
cl = rd("rq_m110_chipfine_005_cloud20.csv"); cs = rd("rq_m110_chipfine_005_cs.csv")
rn = [0, 0.025, 0.05, 0.1, 0.2]
vals = [sel(c05, "after", 0.0), sel(cl, "after", 0.00025), sel(pd.concat([cs, cl]), "after", 0.0005),
        sel(cs, "after", 0.001), sel(cs, "after", 0.002)]
report["B_ideal"] = line(b, rn, vals, "Seed 0, ideal converters (20 / 8 / 12 / 4 / 4 chips)", BLUE)
d14 = rd("rq_m110_chipfine_005_d14a12_jane*.csv", "rq_m110_chipfine_005_d14a12_laptop_c*.csv")
report["B_d14"] = line(b, [0, 0.05], [sel(d14, "after", 0.0), sel(d14, "after", 0.0005)],
                       "Seed 0, DAC 14 / ADC 12 (20 / 16 chips)", ORANGE, "D")
s1 = rd("rq_m110_s1_chipfine_005*.csv")
report["B_s1"] = line(b, [0, 0.05], [sel(s1, "after", 0.0), sel(s1, "after", 0.0005)],
                      f"Seed 1, ideal converters ({len(sel(s1, 'after', 0.0))} chips)", AQUA, "^")
b.set_xticks(rn, ["0", "0.025", "0.05", "0.1", "0.2"])
b.text(0.2, 98, "0.5% per read averaged:\n400 reads -> 0.025%\n100 reads -> 0.05%\n25 reads -> 0.1%",
       fontsize=7.6, color=INK2, ha="right", va="top")
b.set_title("B. Read noise after calibration (0.5% spread)", loc="left")
style(b, "Read noise per inference after averaging, %")

# ---- C: DAC bits after calibration, ADC 12
dac = {10: rd("rq_m110_chipfine_005_d10a12_jane.csv"), 12: rd("rq_m110_chipfine_005_d12a12_jane.csv"), 14: d14,
       16: rd("rq_m110_chipfine_005_dnone_a12_jane.csv")}
report["C"] = line(c, [10, 12, 14, 16], [sel(dac[k], "after", 0.0) for k in (10, 12, 14, 16)],
                   "Calibrated, ADC 12 bit (4 / 4 / 20 / 4 chips)", BLUE)
dac12i = rd("rq_m110_chipfine_005_d12anone_jane.csv")
report["C_adcideal"] = line(c, [12, 16], [sel(dac12i, "after", 0.0), sel(c05, "after", 0.0)],
                            "Calibrated, ideal ADC (4 / 20 chips)", MAG, "D", "--")
c.set_xticks([10, 12, 14, 16], ["10", "12", "14", "ideal"])
c.set_title("C. Input DAC resolution after calibration (0.5% spread)", loc="left")
c.set_ylabel("Flights arriving (miss < 300,000 km), %")
style(c, "DAC bits")

# ---- D: temperature offset
t25 = rd("cloud_m110_calib_temp.csv"); t25 = t25[t25.stage == "after"]
off = [0, 5, 10]
report["D_25_hot"] = line(d, off, [t25[(t25.temp_c == 25 + o) & (t25.arm == "hot")].pct_arrived.to_numpy(float) for o in off],
                          "No correction (25 C calibration, 4 chips)", GREY, "s", "--")
report["D_25_comp"] = line(d, off, [t25[(t25.temp_c == 25 + o) & (t25.arm == ("hot" if o == 0 else "comp"))].pct_arrived.to_numpy(float) for o in off],
                           "Gain fix only (25 C calibration, 4 chips)", ORANGE, "v")
b50 = rd("cloud_m110_calib_band50.csv"); b50 = b50[b50.stage == "after"]
ts = sorted(b50.temp_c.unique())
report["D_b50"] = line(d, [t - 50 for t in ts], [b50[(b50.temp_c == t) & (b50.arm == ("hot" if t == 50 else "comp"))].pct_arrived.to_numpy(float) for t in ts],
                       "Band at 50 C + gain fix, no read noise (2 chips)", BLUE)
bn = rd("cloud_m110_calib_band50_rn025.csv", "cloud_m110_calib_band50_rn025_k2.csv", "jane_m110_calib_band50_rn025*.csv")
bn = bn[bn.stage == "after"]
tn = [47.5, 50.0, 52.5]
report["D_b50rn"] = line(d, [t - 50 for t in tn], [bn[(bn.temp_c == t) & (bn.arm == ("hot" if t == 50 else "comp"))].pct_arrived.to_numpy(float) for t in tn],
                         "Band at 50 C + gain fix, 0.025% read noise (18 chips)", AQUA, "^")
d.set_xlim(-11, 11)
d.set_title("D. Temperature away from the calibration point", loc="left")
style(d, "Temperature offset from calibration, C")

fig.suptitle("How arrival changes with each hardware flaw (points = mean over chips, bars = 95% bootstrap CI)",
             x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / "line-charts.png")
for k, v in report.items():
    print(k, [(round(s[0], 1), s[3]) for s in v])
