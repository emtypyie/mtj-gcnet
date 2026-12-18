"""Overnight results figure (14 Dec 2026): calibration by spread, read averaging, converter bits,
temperature bands. Reads only the CSVs in docs/review/artifacts/margin-chip-aware/."""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
A = os.path.join(ROOT, "docs", "review", "artifacts", "margin-chip-aware") + "/"
OUT = os.path.join(ROOT, "docs", "review", "figures", "2026-12-14-overnight.png")
rd = lambda f: pd.read_csv(A + f + ".csv")
BLUE, LIGHT, GREY, ORANGE, DARK = "#2a7fbf", "#9fc3e3", "#c9ced6", "#d9822b", "#222"

def sel(d, stage, rn=0.0, nr=1):
    return d[(d.stage == stage) & (d.read_noise == rn) & (d.n_reads == nr)].pct_arrived

fig, ax = plt.subplots(2, 2, figsize=(15, 10.5))
plt.subplots_adjust(hspace=0.42, wspace=0.25)

# A: calibration before / after by spread (no read noise) ----------------------------------
a = ax[0, 0]
groups = {"0.2%": [rd("rq_m110_chipfine_002_jane")],
          "0.5%": [rd("rq_m110_chipfine_005_jane"), rd("rq_m110_chipfine_005"), rd("rq_m110_chipfine_005_cs")],
          "1%": [rd("rq_m110_chipfine_010_jane"), rd("rq_m110_chipfine_010")]}
for i, (g, ds) in enumerate(groups.items()):
    b = pd.concat([sel(d, "before") for d in ds]); f = pd.concat([sel(d, "after") for d in ds])
    for off, v, c, lab in [(-0.2, b, GREY, "Before calibration"), (0.2, f, BLUE, "After calibration")]:
        a.bar(i + off, v.mean(), 0.38, color=c, label=lab if i == 0 else None)
        a.scatter(np.full(len(v), i + off) + np.linspace(-0.1, 0.1, len(v)), v, s=14, color=DARK, zorder=3)
        a.text(i + off, v.mean() + 3, f"{v.mean():.0f}%", ha="center", fontsize=10)
    a.text(i, -14, f"{len(f)} chips", ha="center", fontsize=8.5, color="#555")
a.set_xticks(range(3)); a.set_xticklabels([f"{g} spread" for g in groups]); a.set_ylim(-18, 112)
a.set_ylabel("% of flights arriving"); a.legend(frameon=False, fontsize=9, loc="upper right")
a.set_title("A. Per-chip calibration, no read noise", loc="left", fontsize=11.5)

# B: read averaging (0.5% spread, calibrated, 0.5% read noise) --------------------------------
b_ = ax[0, 1]
j5, l5, cs = rd("rq_m110_chipfine_005_jane"), rd("rq_m110_chipfine_005"), rd("rq_m110_chipfine_005_cs")
real = {1: pd.concat([sel(j5, "after", .005, 1), sel(l5, "after", .005, 1)]),
        16: pd.concat([sel(j5, "after", .005, 16), sel(l5, "after", .005, 16)]),
        100: sel(l5, "after", .005, 100)}
x = list(real); y = [real[k].mean() for k in x]
b_.plot(x, y, "-o", color=BLUE, lw=2, ms=7, label="Real averaged reads (laptop + jane)")
for k in x:
    b_.text(k, real[k].mean() + 4, f"{real[k].mean():.0f}%", ha="center", fontsize=9.5, color=BLUE)
eq = {0.002: 6.25, 0.001: 25, 0.0005: 100}
ys = [sel(cs, "after", rn, 1).mean() for rn in eq]
b_.plot(list(eq.values()), ys, "--s", color=ORANGE, lw=1.5, ms=6, label="Equivalent lower noise, 1 read (codespace)")
nn = sel(cs, "after").mean()
b_.axhline(nn, color="#888", ls=":", lw=1); b_.text(1.05, nn + 2, f"no read noise: {nn:.0f}%", fontsize=8.5, color="#666")
b_.set_xscale("log"); b_.set_xticks([1, 6, 16, 25, 64, 100]); b_.set_xticklabels(["1", "6", "16", "25", "64", "100"])
b_.set_ylim(-5, 110); b_.set_xlabel("Reads averaged per guidance step (0.5% read noise each)")
b_.set_ylabel("% of flights arriving"); b_.legend(frameon=False, fontsize=9, loc="center left")
b_.set_title("B. Read averaging on calibrated chips (0.5% spread)", loc="left", fontsize=11.5)

# C: converter bits after calibration ----------------------------------------------------------
c = ax[1, 0]
conv = [("Ideal DAC, ideal ADC", sel(j5, "after")),
        ("Ideal DAC, ADC 12", rd("rq_m110_chipfine_005_dnone_a12_jane").query("stage=='after'").pct_arrived),
        ("DAC 14, ADC 12", rd("rq_m110_chipfine_005_d14a12_jane").query("stage=='after'").pct_arrived),
        ("DAC 12, ideal ADC", rd("rq_m110_chipfine_005_d12anone_jane").query("stage=='after'").pct_arrived),
        ("DAC 12, ADC 12", rd("rq_m110_chipfine_005_d12a12_jane").query("stage=='after'").pct_arrived),
        ("DAC 10, ADC 12", rd("rq_m110_chipfine_005_d10a12_jane").query("stage=='after'").pct_arrived)]
for i, (lab, v) in enumerate(conv):
    m = v.mean(); col = BLUE if m >= 90 else (LIGHT if m >= 50 else GREY)
    c.barh(i, m, 0.65, color=col)
    c.scatter(v, np.full(len(v), i), s=14, color=DARK, zorder=3)
    c.text(max(m, v.max()) + 2, i, f"{m:.0f}%", va="center", fontsize=10)
c.set_yticks(range(len(conv))); c.set_yticklabels([l for l, _ in conv]); c.invert_yaxis()
c.set_xlim(0, 112); c.set_xlabel("% of flights arriving (calibrated, 0.5% spread, jane chips 4-7)")
c.set_title("C. Converter bits after calibration: the DAC is the wall", loc="left", fontsize=11.5)

# D: temperature ------------------------------------------------------------------------------
d_ = ax[1, 1]
def curve(df, cal):
    df = df[(df.stage == "after") & ((df.arm == "comp") | (df.temp_c == cal))]
    g = df.groupby("temp_c").pct_arrived.mean()
    return g.index - cal, g.values
for f, cal, lab, col, ls in [("cloud_m110_calib_temp", 25, "0.5% spread, calibrated at 25 °C (4 chips)", GREY, "-"),
                             ("cloud_m110_calib_band50", 50, "0.5% spread, calibrated at 50 °C (2 chips)", BLUE, "-"),
                             ("cloud_m110_calib_band100", 100, "0.5% spread, calibrated at 100 °C (2 chips)", "#1b4f7a", "-"),
                             ("cloud_m110_calib_band50_rn025", 50, "same at 50 °C + 0.025% read noise (4 chips)", ORANGE, "--"),
                             ("cs_m110_calib_temp_002", 25, "0.2% spread, calibrated at 25 °C (2 chips)", "#5aa469", "-")]:
    xx, yy = curve(rd(f), cal)
    d_.plot(xx, yy, ls, marker="o", ms=5, color=col, lw=2, label=lab)
d_.axvspan(-5, 5, color="#2a7fbf", alpha=0.06); d_.text(0, 104, "±5 °C band", ha="center", fontsize=8.5, color="#555")
d_.set_xlim(-12, 52); d_.set_ylim(-5, 110)
d_.set_xlabel("Temperature minus calibration temperature (°C); temperature sensor + gain fix on")
d_.set_ylabel("% of flights arriving"); d_.legend(frameon=False, fontsize=8.5, loc="upper right")
d_.set_title("D. Temperature: calibrate per ~10 °C band", loc="left", fontsize=11.5)

for a_ in ax.flat:
    for s in ["top", "right"]: a_.spines[s].set_visible(False)
    a_.grid(alpha=.2)
fig.suptitle("Overnight results, 13-14 Dec: 8-bit chip-aware margin net on simulated MTJ chips", x=0.06, ha="left", fontsize=13)
fig.text(0.06, 0.01, "Each flight arrives if final miss < 300,000 km; 100 held-out flights per chip. Without the gain fix, +2 to +5 °C gives 0% on every chip. "
         "Dots = individual chips. Source: docs/review/artifacts/margin-chip-aware/.", fontsize=8, color="#555")
plt.savefig(OUT, dpi=160, bbox_inches="tight")
print(OUT)
