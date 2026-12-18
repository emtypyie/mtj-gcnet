"""One Instagram-story slide (1080 x 1920 PNG, white, plain): 100 flights on an ideal vs a flawed chip, plus four result graphs, redrawn from the verified CSVs (16 Dec 2026).

Minimal generic labels only (no title, no method details: the work is unpublished).
All content sits inside the story-safe band (clear of the top 250 px and bottom 340 px).
Numbers come from the same CSV pools as scripts 30, 39 and 40; nothing is simulated here.
Run from the repo root:  python code/scripts/44_story_slide.py [--fly]  ->  docs/paper/story/story.png
(--fly, or a missing docs/paper/story/traj_story.npz, re-flies the 200 flights: ~10 s, needs torch.)
Needs numpy, pandas, matplotlib (Inter font if installed; falls back to DejaVu Sans).
"""
import dataclasses
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "docs/review/artifacts"
A = ART / "margin-chip-aware"
OUT = ROOT / "docs/paper/story"
OUT.mkdir(parents=True, exist_ok=True)

BG, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY, RED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#dc3c3d"
FONT = "Inter" if any("Inter" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": FONT, "font.size": 18, "figure.facecolor": BG, "axes.facecolor": BG,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
    "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.major.size": 5, "ytick.major.size": 5,
    "xtick.major.pad": 6, "ytick.major.pad": 6, "axes.labelpad": 8, "axes.labelsize": 18,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.frameon": False, "legend.fontsize": 16,
    "legend.labelcolor": INK2,
})
W, H, DPI = 10.8, 19.2, 100            # 1080 x 1920 px
SAFE_TOP, SAFE_BOT = 250 / 1920, 340 / 1920


def fly_cache():
    """Fly held-out starts 500-599 on an ideal 8-bit chip and on chip 13 at 0.5% spread (uncalibrated) with the
    margin net, as in script 35 (same seed, same flights). Needs torch, code/runs/big_m110/{gcnet_m110_hw_w8.pt,
    data_eval.npz}. ADC ranges use 8000 eval states (0-499) because data_train.npz is not needed for this; the
    result matches script 35 (ideal median 135k km / 100%, spread 17.7M km / 0%)."""
    import importlib.util
    import torch
    sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code/scripts"))
    from gcnet import dynamics as D, robust as R, immunity as I
    from gcnet.config import MTJConfig
    from gcnet.margin import MarginNet
    spec = importlib.util.spec_from_file_location("t35", ROOT / "code/scripts/35_trajectory_figure.py")
    t35 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t35)
    rd = ROOT / "code/runs/big_m110"
    ck = torch.load(rd / "gcnet_m110_hw_w8.pt", map_location="cpu")
    net = MarginNet(g=float(ck["state_dict"]["g"])); net.load_state_dict(ck["state_dict"]); net.eval()
    ev = np.load(rd / "data_eval.npz")
    X0 = torch.as_tensor(ev["x_start"][500:600]).float(); T = torch.as_tensor(ev["T64"][500:600]).float()
    S = ev["states"][:500].reshape(-1, 6)
    xcal = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()
    base = dataclasses.replace(MTJConfig(), weight_bits=8, tmr=1.5, read_noise=0.0, dac_bits=None, adc_bits=None)
    tgt = np.asarray(D.X_TARGET)
    out = dict(expert=ev["states"][500:600, :, :2].astype(np.float32), target=tgt[:3])
    for key, sig in [("ideal", 0.0), ("spread", 0.005)]:
        chip = I.build_chip(net, dataclasses.replace(base, device_sigma=sig), xcal, seed=13)
        torch.manual_seed(0)
        with torch.no_grad():
            P = t35.fly_record(R.raw_policy(chip, net), X0, T).numpy()
        out[key + "_miss"] = np.linalg.norm(P[:, -1, :3] - tgt[:3], axis=1) * D.AU / 1e3
        out[key] = P[:, ::2, :2].astype(np.float32)
        print(key, f"median {np.median(out[key + '_miss']):.4g} km, {100 * np.mean(out[key + '_miss'] < 3e5):.0f}% arrive")
    np.savez_compressed(OUT / "traj_story.npz", **out)


def rd(*patterns):
    fs = sorted({f for p in patterns for f in glob.glob(str(A / p)) if "PARTIAL" not in f})
    assert fs, patterns
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def sel(d, stage, rn, n_reads=1):
    d = d[(d.stage == stage) & np.isclose(d.read_noise, rn)]
    if "n_reads" in d:
        d = d[d.n_reads == n_reads]
    return d.pct_arrived.to_numpy(float)


def line(ax, xs, vals, color, marker="o", ls="-", label=None):
    m = np.array([np.mean(v) for v in vals])
    ax.plot(xs, m, ls=ls, marker=marker, color=color, lw=2.5, ms=8, mec=BG, mew=1.2, label=label, zorder=3)
    return m


def pct_axis(ax):
    ax.set_ylim(-5, 108); ax.set_yticks([0, 50, 100], ["0", "50", "100%"])


# ------------------------------------------------------------------ layout: trajectories on top, 2 x 2 charts below
TRAJ = OUT / "traj_story.npz"
if "--fly" in sys.argv or not TRAJ.exists():
    fly_cache()
fig = plt.figure(figsize=(W, H), dpi=DPI)
top, bot = 1 - SAFE_TOP - 0.01, SAFE_BOT + 0.03
tw = 0.43                                       # square trajectory panels
th = tw * W / H
tax = [fig.add_axes([0.05 + c * 0.48, top - 0.035 - th, tw, th]) for c in range(2)]
ctop = top - 0.035 - th - 0.02
rowh = (ctop - bot) / 2
ph = rowh - 0.095
x0s, pw = (0.13, 0.61), 0.33
axes = []
for r in range(2):
    for c in range(2):
        y = ctop - (r + 1) * rowh + 0.05
        axes.append(fig.add_axes([x0s[c], y, pw, ph]))
for ax in axes:
    ax.grid(color=GRID, lw=1.1); ax.set_axisbelow(True)


def label(ax, title, stat=None, color=None):
    """Plain panel title above the axes (stat/colour kept in the call sites for reference, not drawn)."""
    b = ax.get_position()
    fig.text(b.x0 - 0.07, b.y1 + 0.022, title, color=INK, fontsize=22, fontweight="semibold", va="bottom")


# ------------------------------------------------------------------ data (same pools as scripts 30/39/40)
c05 = rd("rq_m110_chipfine_005.csv", "rq_m110_chipfine_005_jane.csv", "rq_m110_chipfine_005_cs.csv",
         "rq_m110_chipfine_005_cloud20.csv")

# 1 before / after calibration
ax = axes[0]
rng = np.random.default_rng(3)
ms = []
for x, v, c in [(0, sel(c05, "before", 0.0), GREY), (1, sel(c05, "after", 0.0), BLUE)]:
    ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=45, color=c, alpha=0.85, edgecolor=BG, lw=1, zorder=3)
    ax.plot([x - 0.27, x + 0.27], [v.mean()] * 2, color=INK, lw=2.5, solid_capstyle="butt", zorder=4)
    ms.append(v.mean())
ax.set_xticks([0, 1], ["before", "after"]); ax.set_xlim(-0.55, 1.55); ax.grid(axis="x", visible=False)
pct_axis(ax)
label(ax, "Calibration")

# 2 read noise
cl = rd("rq_m110_chipfine_005_cloud20.csv"); cs = rd("rq_m110_chipfine_005_cs.csv")
ax = axes[1]
rn = [0, 0.025, 0.05, 0.1, 0.2]
m = line(ax, rn, [sel(c05, "after", 0.0), sel(cl, "after", 0.00025), sel(pd.concat([cs, cl]), "after", 0.0005),
                  sel(cs, "after", 0.001), sel(cs, "after", 0.002)], BLUE)
ax.set_xticks([0, 0.1, 0.2], ["0", "0.1", "0.2%"]); ax.set_xlabel("read noise"); pct_axis(ax)
label(ax, "Read noise")

# 3 DAC bits
d14 = rd("rq_m110_chipfine_005_d14a12_jane*.csv", "rq_m110_chipfine_005_d14a12_laptop_c*.csv")
dac = {10: rd("rq_m110_chipfine_005_d10a12_jane.csv"), 12: rd("rq_m110_chipfine_005_d12a12_jane.csv"), 14: d14,
       16: rd("rq_m110_chipfine_005_dnone_a12_jane.csv")}
ax = axes[2]
m = line(ax, [10, 12, 14, 16], [sel(dac[k], "after", 0.0) for k in (10, 12, 14, 16)], BLUE)
ax.set_xticks([10, 12, 14, 16], ["10", "12", "14", "∞"]); ax.set_xlim(9.4, 16.6)
ax.set_xlabel("DAC bits"); pct_axis(ax)
label(ax, "Input resolution")

# 5 flips -> dead chips (same bins as script 30: asym chips, k = 0, all protocols)
P = {t: pd.read_csv(ART / "rq3-protection" / f"rq3_prot_{t}.csv") for t in ("ow1", "ow30", "rtw")}
k0 = pd.concat([d[(d.protect_top_slices == 0) & (d.arm == "asym")] for d in P.values()])
k0 = k0.assign(flips=k0.fail_PA + k0.fail_AP, pct=k0.pct_arrived * 100)
lab, dead = [], []
for lo, hi, name in [(0, 0, "0"), (1, 3, "1–3"), (4, 6, "4–6"), (7, 99, "7+")]:
    x = k0[(k0.flips >= lo) & (k0.flips <= hi)].pct.values
    if len(x):
        lab.append(name); dead.append(100 * np.mean(x == 0))
ax = axes[3]
xs = np.arange(len(lab))
ax.bar(xs, dead, width=0.6, color=BLUE, zorder=3)
for x, d in zip(xs, dead):
    ax.text(x, d + 4, f"{d:.0f}%", ha="center", va="bottom", color=INK, fontsize=17)
ax.set_xticks(xs, lab); ax.grid(axis="x", visible=False)
ax.set_xlabel("bit flips"); ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100], ["0", "50", "100%"])
label(ax, "Chips that fail")

# ------------------------------------------------------------------ trajectories (100 held-out flights)
z = np.load(TRAJ)
for ax, key, color, title in [(tax[0], "ideal", BLUE, "Ideal chip"), (tax[1], "spread", RED, "Flawed chip")]:
    P, miss = z[key], z[key + "_miss"]
    for k in range(len(P)):
        ax.plot(P[k, :, 0], P[k, :, 1], color=color, lw=0.7, alpha=0.25)
    e = z["expert"][0]
    ax.plot(e[:, 0], e[:, 1], color=INK, lw=1.0, ls=(0, (1, 2)))
    ax.scatter(P[:, 0, 0], P[:, 0, 1], s=6, color=INK2, zorder=4)
    ax.scatter(0, 0, s=110, color="#f2a600", edgecolor=INK, lw=0.6, zorder=5)
    ax.scatter(*z["target"][:2], marker="*", s=320, color=INK, zorder=6)
    ax.set_aspect("equal"); ax.set_xlim(-3.5, 2.9); ax.set_ylim(-3.5, 3.1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(GRID)
    ins = ax.inset_axes([0.17, 0.5, 0.33, 0.33])  # end points around the target, million km
    AUkm = 1.495978707e8
    dx, dy = ((P[:, -1, 0] - z["target"][0]) * AUkm / 1e6, (P[:, -1, 1] - z["target"][1]) * AUkm / 1e6)
    lim = 1.5
    ok = (np.abs(dx) < lim) & (np.abs(dy) < lim)
    ins.scatter(dx[ok], dy[ok], s=8, color=color, edgecolor="none")
    ins.add_patch(plt.Circle((0, 0), 0.3, fill=False, color=INK, lw=1.0, ls=(0, (3, 2))))
    ins.scatter(0, 0, marker="*", s=60, color=INK, zorder=5)
    if not ok.any():
        ins.annotate("", xy=(1.45, 1.45), xytext=(0.5, 0.5), arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
    ins.set_xlim(-lim, lim); ins.set_ylim(-lim, lim); ins.set_aspect("equal")
    ins.set_xticks([]); ins.set_yticks([]); ins.set_facecolor("#fafafa")
    for sp in ins.spines.values():
        sp.set_color(GRID)
    b = ax.get_position()
    fig.text(b.x0, b.y1 + 0.008, title, color=INK, fontsize=22, fontweight="semibold", va="bottom")
    fig.text(b.x1, b.y1 + 0.008, f"{100 * np.mean(miss < 3e5):.0f}% arrive", color=color, fontsize=20,
             ha="right", va="bottom")

fig.savefig(OUT / "story.png", dpi=DPI, facecolor=BG)
print("saved", OUT / "story.png")
