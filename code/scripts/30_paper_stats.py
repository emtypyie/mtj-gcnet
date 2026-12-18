"""Paper statistics and figures from pushed, verified CSVs only (13 Dec 2026).

Reads docs/review/artifacts/{rq3-jane,rq3-protection,mtj-pilot,margin-seeds}
and writes docs/paper/stats.json plus docs/paper/figures/p*.png.
Run from the repo root:  python code/scripts/30_paper_stats.py
Needs numpy, pandas, scipy, matplotlib. No simulation is run here.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ART = os.path.join(ROOT, "docs", "review", "artifacts")
OUT_FIG = os.path.join(ROOT, "docs", "paper", "figures")
OUT_JSON = os.path.join(ROOT, "docs", "paper", "stats.json")
RNG = np.random.default_rng(0)
B = 10000  # bootstrap resamples

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300,
})


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def boot_mean_ci(x):
    x = np.asarray(x, float)
    m = RNG.choice(x, size=(B, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_paired_diff_ci(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return boot_mean_ci(d)


S = {}

# ---------------------------------------------------------------- baseline rates
S["float_vs_clean14_100flights"] = {
    "float_pct": 89, "float_wilson95": wilson(89, 100),
    "clean14_pct": 11, "clean14_wilson95": wilson(11, 100),
    "source": "docs/review/2026-12-13-rq3-protection.md (100 held-out starts)",
}

# ---------------------------------------------------------------- RQ3 direction (jane, 710k chip criterion)
j = pd.read_csv(os.path.join(ART, "rq3-jane", "rq3_jane.csv"))
j["fail710"] = j.pos_km_median > 710_000
fis = []
for (w, prog, r), g in j[j.wer_mean > 0].groupby(["wer_mean", "programming", "wer_ratio"]):
    a, s = g[g.arm == "asym"], g[g.arm == "sym"]
    ka, ks = int(a.fail710.sum()), int(s.fail710.sum())
    _, p = stats.fisher_exact([[ka, len(a) - ka], [ks, len(s) - ks]])
    fis.append(dict(wer=w, protocol=prog, ratio=r, asym_fail=ka, sym_fail=ks,
                    n=len(a), fisher_p=round(float(p), 3)))
S["rq3_direction_fisher_710k_chip_median"] = fis

# ---------------------------------------------------------------- RQ3 at frozen 300k rule (protection runs, k=0)
P = {}
for tag in ["ow1", "ow30", "rtw"]:
    P[tag] = pd.read_csv(os.path.join(ART, "rq3-protection", f"rq3_prot_{tag}.csv"))
names = {"ow1": "overwrite, ratio 1", "ow30": "overwrite, ratio 30", "rtw": "reset_then_write"}

paired = []
for tag, d in P.items():
    for w in [1e-6, 1e-5]:
        g = d[(d.wer_mean == w) & (d.protect_top_slices == 0)]
        a = g[g.arm == "asym"].sort_values("chip").pct_arrived.values * 100
        s = g[g.arm == "sym"].sort_values("chip").pct_arrived.values * 100
        diff = a - s
        p = stats.wilcoxon(a, s).pvalue if np.any(diff != 0) else 1.0
        paired.append(dict(protocol=names[tag], wer=w, n_pairs=len(a),
                           asym_mean_pct=round(a.mean(), 1), sym_mean_pct=round(s.mean(), 1),
                           diff_ci95=[round(x, 1) for x in boot_paired_diff_ci(a, s)],
                           wilcoxon_p=round(float(p), 3)))
S["rq3_direction_paired_300k"] = paired

# flips vs arrival (asymmetric chips, k = 0, all protocols, WER 1e-6 and 1e-5)
k0 = pd.concat([d[(d.protect_top_slices == 0) & (d.arm == "asym")] for d in P.values()])
k0 = k0.assign(flips=k0.fail_PA + k0.fail_AP, pct=k0.pct_arrived * 100)
bins = [(0, 0, "0"), (1, 3, "1-3"), (4, 6, "4-6"), (7, 99, "7 or more")]
fl = []
for lo, hi, lab in bins:
    x = k0[(k0.flips >= lo) & (k0.flips <= hi)].pct.values
    if len(x):
        fl.append(dict(flips=lab, chips=int(len(x)), mean_pct=round(x.mean(), 1),
                       ci95=[round(v, 1) for v in boot_mean_ci(x)],
                       pct_chips_zero_arrivals=round(100 * np.mean(x == 0), 1),
                       zero_wilson95=wilson(int(np.sum(x == 0)), len(x))))
rho, pr = stats.spearmanr(k0.flips, k0.pct)
S["rq3_flips_vs_arrival_300k"] = dict(bins=fl, spearman_rho=round(float(rho), 3),
                                      spearman_p=float(pr), n_chips=int(len(k0)))

# protection at 1e-5 (asym), paired by chip against k = 0
prot = []
for tag, d in P.items():
    g = d[(d.wer_mean == 1e-5) & (d.arm == "asym")]
    base = g[(g.protect_top_slices == 0)].sort_values("chip").pct_arrived.values * 100
    for k, f in [(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (2, 0.1)]:
        x = g[(g.protect_top_slices == k) & (g.protect_factor == f)].sort_values("chip")
        if not len(x):
            continue
        v = x.pct_arrived.values * 100
        row = dict(protocol=names[tag], k=k, factor=f, chips=len(v), mean_pct=round(v.mean(), 1),
                   ci95=[round(c, 1) for c in boot_mean_ci(v)],
                   median_chip_miss_km=float(np.median(x.pos_km_median)))
        if k > 0:
            row["wilcoxon_p_vs_k0"] = float(stats.wilcoxon(v, base).pvalue)
        prot.append(row)
S["rq3_protection_1e-5_asym_300k"] = prot

# ---------------------------------------------------------------- margin seeds (q8 rows)
ms = []
for s in [1, 2, 3]:
    d = pd.read_csv(os.path.join(ART, "margin-seeds", f"cs_s{s}.csv"))
    for net, arm in [(f"m110_s{s}", "T x1.10"), (f"t100_s{s}", "T x1.00")]:
        r = d[(d.net == net) & (d.cond == "q8")].iloc[0]
        k = int(round(r.pct_under_tol * r.n / 100))
        ms.append(dict(seed=s, arm=arm, n=int(r.n), pct=round(float(r.pct_under_tol), 1),
                       wilson95=wilson(k, int(r.n)), median_km=float(r.median_km)))
S["margin_seeds_q8_300k"] = ms
m = pd.DataFrame(ms)
a, b = m[m.arm == "T x1.10"].pct.values, m[m.arm == "T x1.00"].pct.values
S["margin_seeds_summary"] = dict(t110_mean=round(a.mean(), 1), t110_sd=round(a.std(), 1),
                                 t100_mean=round(b.mean(), 1), t100_sd=round(b.std(), 1),
                                 note="population sd over 3 seeds; better on 3/3 seeds")

# ---------------------------------------------------------------- weight bits (big refined2, ideal chip)
wb = pd.read_csv(os.path.join(ART, "mtj-pilot", "big_wbits.csv"))
S["weight_bits_big_refined2"] = [dict(bits=r.weight_bits, median_km=float(r.pos_km_median),
                                      ol_err_mean=float(r.ol_err_vs_float_mean),
                                      ol_err_median=float(r.ol_err_vs_float_median))
                                 for r in wb.itertuples()]

with open(OUT_JSON, "w") as f:
    json.dump(S, f, indent=1, default=float)

# ================================================================ figures
os.makedirs(OUT_FIG, exist_ok=True)

# P1: weight bits vs median miss
fig, ax = plt.subplots(figsize=(3.4, 2.4))
w = wb[wb.weight_bits != "-"]
bits = w.weight_bits.astype(int).values
ax.plot(bits, w.pos_km_median.values, "-o", color=BLUE, lw=2, ms=6, label="ideal MTJ chip")
ax.axhline(float(wb[wb.weight_bits == "-"].pos_km_median.iloc[0]), color=INK2, ls="--", lw=1)
ax.text(8.1, 1.15e5, "float network", color=INK2, fontsize=8)
ax.axhline(3e5, color=ORANGE, ls=":", lw=1.2)
ax.text(8.1, 3.4e5, "300,000 km success line", color=INK2, fontsize=8)
for x, y in zip(bits, w.pos_km_median.values):
    ax.annotate(f"{y/1e6:.2g}M km" if y >= 1e6 else f"{y/1e3:.0f}k km", (x, y),
                textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK)
ax.set_yscale("log"); ax.set_xticks([8, 10, 12, 14]); ax.set_xlim(7.6, 15.2)
ax.set_xlabel("weight bits"); ax.set_ylabel("median final miss (km)")
fig.tight_layout(); fig.savefig(os.path.join(OUT_FIG, "p1-weight-bits.png")); plt.close(fig)

# P2: share of chips with no flight arriving, by flip count
fig, ax = plt.subplots(figsize=(3.4, 2.4))
xs = np.arange(len(fl))
y = [r["pct_chips_zero_arrivals"] for r in fl]
lo = [r["pct_chips_zero_arrivals"] - r["zero_wilson95"][0] for r in fl]
hi = [r["zero_wilson95"][1] - r["pct_chips_zero_arrivals"] for r in fl]
ax.bar(xs, y, width=0.6, color=BLUE, yerr=[lo, hi], capsize=3, error_kw=dict(ecolor=INK, lw=1))
for x_, r in zip(xs, fl):
    ax.text(x_, r["zero_wilson95"][1] + 3, f"{r['pct_chips_zero_arrivals']:.0f}%", ha="center", fontsize=8, color=INK)
ax.set_xticks(xs, [f"{r['flips']}\n({r['chips']} chips)" for r in fl])
ax.set_ylim(0, 100)
ax.set_xlabel("flipped cells on the chip"); ax.set_ylabel("chips with 0% arriving")
ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT_FIG, "p2-flips-vs-arrival.png")); plt.close(fig)

# P3: protection
fig, ax = plt.subplots(figsize=(3.4, 2.4))
cols = {"overwrite, ratio 1": BLUE, "overwrite, ratio 30": ORANGE, "reset_then_write": AQUA}
off = {"overwrite, ratio 1": -0.12, "overwrite, ratio 30": 0.0, "reset_then_write": 0.12}
for name, c in cols.items():
    rr = [r for r in prot if r["protocol"] == name and r["factor"] == 0.0]
    x = np.array([r["k"] for r in rr]) + off[name]
    y = np.array([r["mean_pct"] for r in rr])
    e = np.array([[r["mean_pct"] - r["ci95"][0], r["ci95"][1] - r["mean_pct"]] for r in rr]).T
    ax.errorbar(x, y, yerr=e, fmt="-o", color=c, lw=2, ms=5, capsize=2, label=name)
ax.axhline(11, color=INK2, ls="--", lw=1)
ax.text(3.3, 10.2, "no write errors (11%)", color=INK2, fontsize=7, ha="right", va="top")
ax.set_xticks([0, 1, 2, 3], ["0\n0%", "1\n7.7%", "2\n15.4%", "3\n23.1%"])
ax.set_xlabel("protected top slices k (share of cells)")
ax.set_ylabel("flights arriving (%)")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.02))
ax.set_ylim(0, 36)
fig.tight_layout(); fig.savefig(os.path.join(OUT_FIG, "p3-top-slice-protection.png")); plt.close(fig)

# P4: margin seeds
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for i, (arm, c) in enumerate([("T x1.00", ORANGE), ("T x1.10", BLUE)]):
    rr = m[m.arm == arm]
    for j_, r in enumerate(rr.itertuples()):
        y = i + (j_ - 1) * 0.2
        ax.errorbar(r.pct, y, xerr=[[r.pct - r.wilson95[0]], [r.wilson95[1] - r.pct]],
                    fmt="o", color=c, ms=6, capsize=2, lw=1.2)
        ax.text(r.wilson95[1] + 1.5, y, f"seed {r.seed}", va="center", fontsize=7, color=INK2)
ax.set_yticks([0, 1], ["no margin\n(T x1.00)", "10% margin\n(T x1.10)"])
ax.set_ylim(-0.6, 1.6); ax.set_xlim(-2, 80)
ax.set_xlabel("flights arriving (%), 500 flights per seed")
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT_FIG, "p4-margin-seeds.png")); plt.close(fig)

print(json.dumps(S, indent=1, default=float))
