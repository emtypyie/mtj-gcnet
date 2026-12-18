"""Three plain figures from the 14 Dec verified results.

1. 2026-12-14-calibration-20chips.png : per-chip arrival after calibration (0.5% spread), mean + 95% bootstrap CI.
2. 2026-12-14-vs-literature.png       : what our closed-loop chip needs vs hardware values other papers report/assume.
3. 2026-12-14-recipe-ladder.png       : from raw chip to calibrated chip, step by step.

All numbers are read from CSVs in docs/review/artifacts/margin-chip-aware/ except the literature values,
which come from our literature maps (docs/mtj-crossbar-lit-map-*.md, docs/gap-E-*.md) and are listed inline.
Run from code/:  python scripts/36_comparison_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "docs/review/artifacts/margin-chip-aware"
OUT = ROOT / "docs/review/figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY, RED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#dc3c3d"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK,
})


def boot_ci(x, n=20000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def one_read(df, rn):
    d = df[(df.n_reads == 1) & np.isclose(df.read_noise, rn)]
    return d


# ---------------------------------------------------------------- data
lap = pd.read_csv(ART / "rq_m110_chipfine_005.csv")          # chips 0-3 (laptop)
jan = pd.read_csv(ART / "rq_m110_chipfine_005_jane.csv")     # chips 4-7
cs = pd.read_csv(ART / "rq_m110_chipfine_005_cs.csv")        # chips 8-11
cl = pd.read_csv(ART / "rq_m110_chipfine_005_cloud20.csv")   # chips 20-27
allc = pd.concat([lap.assign(src="laptop"), jan.assign(src="jane"), cs.assign(src="codespace"), cl.assign(src="cloud")])

before0 = one_read(allc[allc.stage == "before"], 0.0)
after0 = one_read(allc[allc.stage == "after"], 0.0)
after025 = one_read(cl[cl.stage == "after"], 0.00025)
after05 = one_read(pd.concat([cs, cl])[lambda d: d.stage == "after"], 0.0005)
real100 = lap[(lap.stage == "after") & np.isclose(lap.read_noise, 0.005) & (lap.n_reads == 100)]
assert len(before0) == 20 and len(after0) == 20 and len(after025) == 8 and len(after05) == 12, \
    (len(before0), len(after0), len(after025), len(after05))

# ---------------------------------------------------------------- figure 1
groups = [
    ("Before calibration\n(no read noise)", before0.pct_arrived, GREY),
    ("After calibration\n(no read noise)", after0.pct_arrived, BLUE),
    ("After calibration\nread noise 0.025%\n(~400 averaged reads)", after025.pct_arrived, BLUE),
    ("After calibration\nread noise 0.05%\n(~100 averaged reads)", after05.pct_arrived, BLUE),
]
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
rng = np.random.default_rng(1)
for i, (lab, v, c) in enumerate(groups):
    v = np.asarray(v, float)
    ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=34, color=c, alpha=0.75, edgecolor="white", lw=1, zorder=3)
    m, lo, hi = boot_ci(v)
    ax.errorbar(i + 0.32, m, yerr=[[m - lo], [hi - m]], fmt="o", color=INK, ms=6, capsize=5, lw=1.6, zorder=4)
    ax.text(i + 0.42, m, f"{m:.1f}%\n[{lo:.1f}-{hi:.1f}]\n{len(v)} chips", va="center", fontsize=8.5, color=INK)
# the laptop's real 100-read runs (0.5% noise averaged 100x) sit on the 0.05% column as a check
ax.scatter(3 + rng.uniform(-0.17, 0.17, len(real100)), real100.pct_arrived, s=40, facecolor="none",
           edgecolor=ORANGE, lw=1.6, zorder=3, label="laptop: real 100 reads at 0.5% noise (check on the shortcut)")
ax.axhline(95, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.text(-0.45, 96.5, "95% line", fontsize=8, color=INK2)
ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8.8)
ax.set_xlim(-0.5, len(groups) - 0.1)
ax.set_ylim(-4, 108)
ax.set_ylabel("Flights arriving (miss < 300,000 km), %")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), frameon=False, fontsize=8.5)
ax.set_title("Per-chip calibration fixes a 0.5%-spread chip, as long as read noise is averaged down", loc="left")
fig.text(0.01, 0.005, "Each dot = one simulated chip (100 fresh flights). Black = mean with 95% bootstrap interval. "
         "\nChips from four machines (laptop 0-3, jane 4-7, codespace 8-11, cloud 20-27).", fontsize=7.8, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(OUT / "2026-12-14-calibration-20chips.png")
plt.close(fig)

# ---------------------------------------------------------------- figure 2
# literature values: (label, value or (lo, hi), kind) ; kind "assumed" = model/simulation input, "measured" = device data
LIT = {
    "spread": [
        ("Hirtzlin 2019 (STT-MRAM BNN, model)", 5, "assumed"),
        ("Roy, Patil, Shanbhag 2022 (MRAM SNR model)", 4, "assumed"),
        ("STRIDe 2026 (MTJ diameter sigma)", 5, "assumed"),
        ("Chen 2023 (TMR-vs-temperature study)", 5, "assumed"),
        ("Liu 2025 (wafer SOT-MRAM, measured)", (9.4, 10.2), "measured"),
    ],
    "noise": [
        ("Rudge 2025 (same G&CNET, RRAM model)", 1, "assumed"),
        ("Rudge 2025 (same G&CNET, PCM model)", 2, "assumed"),
    ],
    "bits": [
        ("STRIDe 2026 (flash ADC)", (3, 4), "assumed"),
        ("Roy 2022: MRAM needs >= 6-bit ADC", 6, "assumed"),
        ("Rudge 2025 (same G&CNET): DAC", 7, "assumed"),
        ("AIHWKit default (DAC and ADC)", 8, "assumed"),
        ("Rudge 2025 (same G&CNET): ADC", 9, "assumed"),
    ],
    "wer": [
        ("Ray (measured, 10 ns pulse): AP->P / P->AP", (3e-3, 9e-2), "measured"),
        ("Hirtzlin 2019: BNN tolerates up to", 1e-3, "assumed"),
        ("Ray (measured, assist field, 5 ns)", 1e-5, "measured"),
        ("Hu 2019 (256 devices, 5 ns, floor)", 1e-6, "measured"),
        ("Hirtzlin 2019: commercial target", 1e-6, "assumed"),
        ("Zheng 2013: design target", 1.5e-7, "assumed"),
    ],
}
OURS = {
    "spread": [("ours, uncalibrated: 65% arrive", 0.02, ORANGE), ("ours, uncalibrated: 2% arrive", 0.05, RED), ("ours, calibrated: 98% arrive (20 chips)", 0.5, BLUE),
               ("ours, calibrated: 54% arrive (8 chips)", 1.0, ORANGE)],
    "noise": [("ours, calibrated: 96% arrive", 0.025, BLUE), ("ours, calibrated: 82% arrive", 0.05, BLUE),
              ("ours, single read at 0.5%: 0% arrive", 0.5, RED), ("ours, 16 reads (0.125%): 42% arrive", 0.125, ORANGE)],
    "bits": [("ours: ADC 12 bits costs ~5 points (93%)", 12, BLUE), ("ours: DAC 14 bits needed (94%)", 14, BLUE),
             ("ours: DAC 12 bits -> 62%", 12.0, ORANGE), ("ours: DAC 10 bits -> 9%", 10, RED)],
    "wer": [("ours: 1e-6 -> 100% arrive", 1e-6, BLUE), ("ours: 1e-5 -> 65% (84% with top-slice protection)", 1e-5, ORANGE)],
}
panels = [
    ("spread", "A. Cell-to-cell spread (sigma, % of conductance)", True, (0.01, 20)),
    ("noise", "B. Read noise per inference (sigma, %)", True, (0.01, 30)),
    ("bits", "C. Converter resolution (bits)", False, (2, 15.5)),
    ("wer", "D. Write error rate (per write)", True, (5e-8, 0.3)),
]
fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), dpi=200)
for ax, (key, title, logx, xl) in zip(axes.flat, panels):
    rows = [(l, v, GREY, k) for l, v, k in LIT[key]] + [(l, v, c, "ours") for l, v, c in OURS[key]]
    for y, (lab, v, c, kind) in enumerate(rows):
        yy = len(rows) - 1 - y
        if isinstance(v, tuple):
            ax.plot(v, [yy, yy], color=c, lw=6, solid_capstyle="round", zorder=3)
            x0 = v[1]
        else:
            mk = "D" if kind == "ours" else ("o" if kind == "measured" else "s")
            face = c if kind != "assumed" else "white"
            ax.scatter([v], [yy], s=60 if kind == "ours" else 44, marker=mk, facecolor=face, edgecolor=c, lw=1.6, zorder=3)
            x0 = v
    labs = [r[0] for r in rows][::-1]
    ax.set_yticks(range(len(rows)), labs, fontsize=8)
    for t, r in zip(ax.get_yticklabels(), rows[::-1]):
        if r[3] == "ours":
            t.set_fontweight("bold"); t.set_color(INK)
    if logx:
        ax.set_xscale("log")
    ax.set_xlim(*xl)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(len(OURS[key]) - 0.5, color=GRID, lw=1)
    ax.set_title(title, loc="left")
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="s", ls="", mfc="white", mec=GREY, mew=1.6, label="other papers: assumed / modelled value"),
           Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, label="other papers: measured on devices"),
           Line2D([], [], marker="D", ls="", mfc=BLUE, mec=BLUE, label="ours: works (closed loop)"),
           Line2D([], [], marker="D", ls="", mfc=ORANGE, mec=ORANGE, label="ours: borderline"),
           Line2D([], [], marker="D", ls="", mfc=RED, mec=RED, label="ours: fails")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
fig.suptitle("What a closed-loop guidance net needs from the chip, next to what other papers assume or measure",
             x=0.01, ha="left", fontweight="bold", fontsize=12.5, color=INK)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(OUT / "2026-12-14-vs-literature.png")
plt.close(fig)

# ---------------------------------------------------------------- figure 3
def mean_after(path, rn=0.0, n_reads=1, stage="after"):
    d = pd.read_csv(ART / path)
    d = d[(d.stage == stage) & np.isclose(d.read_noise, rn) & (d.n_reads == n_reads)]
    return d.pct_arrived.mean(), d.chip.nunique()

d14, n14 = mean_after("rq_m110_chipfine_005_d14a12_jane.csv")
d12, n12 = mean_after("rq_m110_chipfine_005_d12a12_jane.csv")
d10, n10 = mean_after("rq_m110_chipfine_005_d10a12_jane.csv")
r16, nr16 = mean_after("rq_m110_chipfine_005.csv", 0.005, 16)
r1, nr1 = mean_after("rq_m110_chipfine_005.csv", 0.005, 1)
band = pd.concat([pd.read_csv(ART / "cloud_m110_calib_band50_rn025.csv"), pd.read_csv(ART / "cloud_m110_calib_band50_rn025_k2.csv")])
band = band[band.stage == "after"]
b_c = band[(band.temp_c == 50) & (band.arm == "hot")].pct_arrived.mean()
b_lo = band[(band.temp_c == 47.5) & (band.arm == "comp")].pct_arrived.mean()
b_hi = band[(band.temp_c == 52.5) & (band.arm == "comp")].pct_arrived.mean()
b_hot = band[(band.temp_c != 50) & (band.arm == "hot")].pct_arrived.mean()
nb = band.chip.nunique()

steps = [
    ("Ideal 8-bit chip (no flaws)", 100.0, "1 net", GREY),
    ("Real chip: 0.5% cell spread, no fix", before0.pct_arrived.mean(), "20 chips", RED),
    ("+ measure every cell and fine-tune (calibration)", after0.pct_arrived.mean(), "20 chips", BLUE),
    ("   ... but with 0.5% read noise, 1 read", r1, f"{nr1} chips", RED),
    ("   ... 16 averaged reads", r16, f"{nr16} chips", ORANGE),
    ("   ... ~100 averaged reads (0.05%)", after05.pct_arrived.mean(), "12 chips", BLUE),
    ("   ... ~400 averaged reads (0.025%)", after025.pct_arrived.mean(), "8 chips", BLUE),
    ("Converters after calibration: DAC 10 / ADC 12", d10, f"{n10} chips", RED),
    ("   DAC 12 / ADC 12", d12, f"{n12} chips", ORANGE),
    ("   DAC 14 / ADC 12", d14, f"{n14} chips", BLUE),
    ("Temperature: 2.5 C off calibration, no correction", b_hot, f"{nb} chips", RED),
    ("   band calibration + sensor gain fix, at centre", b_c, f"{nb} chips", BLUE),
    ("   ... 2.5 C below / above centre", (b_lo + b_hi) / 2, f"{nb} chips", BLUE),
]
fig, ax = plt.subplots(figsize=(10, 6.6), dpi=200)
for i, (lab, v, n, c) in enumerate(steps):
    y = len(steps) - 1 - i
    ax.barh(y, v, color=c, height=0.62, zorder=3)
    extra = f"  ({b_lo:.0f}% / {b_hi:.0f}%)" if "below / above" in lab else ""
    ax.text(max(v, 0) + 1.2, y, f"{v:.1f}%{extra}   {n}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(steps)), [s[0] for s in steps][::-1], fontsize=8.8)
ax.set_xlim(0, 125)
ax.set_xticks([0, 25, 50, 75, 100])
ax.axvline(95, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.set_xlabel("Flights arriving (miss < 300,000 km), %  -  all at 0.5% cell spread except the first bar")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("The recipe, one fix at a time", loc="left")
fig.tight_layout()
fig.savefig(OUT / "2026-12-14-recipe-ladder.png")
plt.close(fig)

print("fig1 means", [round(boot_ci(g[1])[0], 2) for g in groups], "real100", real100.pct_arrived.tolist())
print("ladder", [(s[0].strip(), round(s[1], 1)) for s in steps])
