"""Robustness pilots figure: % of flights under 710k km (tolerance NOT frozen) and median miss vs
multiplicative weight noise, for the flat-net pilot and the time-margin pilot.
Reads runs/cloud_robust/*.csv (scripts/21_robust_eval.py). Writes docs/review/figures/2026-12-13-robustness-*.png
"""
import csv, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import CODE

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
rows = []
for p in glob.glob(os.path.join(CODE, "runs", "cloud_robust", "*.csv")):
    rows += list(csv.DictReader(open(p)))
get = lambda n, c, k: next((float(r[k]) for r in rows if r["net"] == n and r["cond"] == c), None)
levels = [0, 1e-4, 3e-4, 1e-3]
conds = ["clean", "mult_0.0001", "mult_0.0003", "mult_0.001"]
xs = [0.3e-4, 1e-4, 3e-4, 1e-3]          # clean drawn at the left edge

def panel(ax, nets, key, title, ylog):
    for i, (n, lab) in enumerate(nets):
        ys = [get(n, c, key) for c in conds]
        if None in ys:
            continue
        ax.plot(xs, ys, color=C[i], lw=2, marker="o", ms=8, mec="white", mew=2, label=lab)
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["float", "0.01%", "0.03%", "0.1%"])
    if ylog: ax.set_yscale("log")
    ax.set_title(title, fontsize=10, loc="left", color="#222")
    ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("multiplicative weight noise (one draw per flight)", fontsize=8, color="#555")
    ax.set_xlim(2.2e-5, 1.4e-3); ax.minorticks_off()

flat = [("ref", "reference (big refined2)"), ("flat_noise", "noise injection"), ("flat_asam", "ASAM"), ("flat_cons", "consistency penalty")]
marg = [("m100", "T x1.00"), ("m105", "T x1.05"), ("m110", "T x1.10")]
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
panel(axs[0], flat, "pct_under_710k", "Flat-net pilot: % flights under 710k km", False)
panel(axs[1], marg, "pct_under_710k", "Time-margin pilot: % flights under 710k km", False)
for a in axs: a.set_ylim(0, 105); a.set_ylabel("% of flights < 710k km", fontsize=8)
axs[0].legend(fontsize=8, frameon=False, loc="lower left"); axs[1].legend(fontsize=8, frameon=False, loc="lower left")
fig.tight_layout()
out = os.path.join(os.path.dirname(CODE), "docs", "review", "figures", "2026-12-13-robustness-noise.png")
fig.savefig(out, dpi=150); print(out)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
panel(axs[0], flat, "median_km", "Flat-net pilot: median miss (km)", True)
panel(axs[1], marg, "median_km", "Time-margin pilot: median miss (km)", True)
for a in axs:
    a.axhline(710e3, color="#999", lw=1, ls="--"); a.text(2.4e-5, 760e3, "710k km (proposed, not frozen)", fontsize=7, color="#777")
axs[0].legend(fontsize=8, frameon=False, loc="upper left"); axs[1].legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout()
out2 = out.replace("noise.png", "median.png"); fig.savefig(out2, dpi=150); print(out2)
