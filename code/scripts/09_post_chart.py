"""Post-ready refinement chart from real run data (no dashboard).

Reads the BC closed-loop errors (iter 0) and the live refinement log, and renders
one clean figure you can post or drop into a slide.

    python code/scripts/09_post_chart.py --theme light
    python code/scripts/09_post_chart.py --theme dark --square
"""
import argparse
import csv
import os
import re
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITER_RE = re.compile(
    r"^iter\s+(\d+)\s+loss\s+(\S+).*?val pos mean\s+(\S+)\s*km median\s+(\S+)\s*km"
    r".*?vel mean\s+(\S+)\s*m/s"
)

THEMES = {
    "light": dict(bg="#ffffff", fg="#14181f", sub="#5c6672", accent="#155eef",
                  accent2="#9db9ff", grid="#e6e9ef"),
    "dark": dict(bg="#0d1117", fg="#e6edf3", sub="#8b949e", accent="#4d9fff",
                 accent2="#1f6feb", grid="#1f2630"),
}


def read_flights(path):
    pos, vel = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pos.append(float(row["pos_err_km"]))
            vel.append(float(row["vel_err_ms"]))
    return pos, vel


def parse_log(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = ITER_RE.match(line.strip())
            if m:
                rows.append(dict(it=int(m[1]), mean=float(m[3]),
                                 median=float(m[4]), vel=float(m[5])))
    return rows


def fmt_km(v, _=None):
    if v >= 1e6:
        return "%.1fM" % (v / 1e6)
    if v >= 1e3:
        return "%.0fk" % (v / 1e3)
    return "%.0f" % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    ap.add_argument("--square", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    flights = os.path.join(ROOT, "runs", args.run, "flight_errors_zoh.csv")
    log = os.path.join(ROOT, "refine_gpu.out.log")
    pos, vel = read_flights(flights)
    base_mean, base_med = statistics.mean(pos), statistics.median(pos)
    base_vel = statistics.mean(vel)
    rows = parse_log(os.path.normpath(log))

    xs = [0] + [r["it"] for r in rows]
    mean = [base_mean] + [r["mean"] for r in rows]
    med = [base_med] + [r["median"] for r in rows]
    vv = [base_vel] + [r["vel"] for r in rows]

    t = THEMES[args.theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, ax = plt.subplots(figsize=(8, 8) if args.square else (10, 6), dpi=200)
    fig.patch.set_facecolor(t["bg"]); ax.set_facecolor(t["bg"])

    ax.plot(xs, mean, color=t["accent"], lw=2.6, marker="o", ms=4,
            mec=t["bg"], mew=0.6, zorder=3, label="mean")
    ax.plot(xs, med, color=t["accent2"], lw=1.6, ls=(0, (4, 2)), zorder=2, label="median")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_km))
    ax.set_xlim(0, max(xs[-1], 10))
    lo = min(min(mean), min(med))
    hi = max(max(mean), max(med))
    ax.set_ylim(lo * 0.72, hi * 1.45)
    ax.set_xlabel("refinement iteration", color=t["sub"])
    ax.set_ylabel("final position miss (km)", color=t["sub"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["grid"])
    ax.tick_params(colors=t["sub"])
    ax.grid(True, which="major", color=t["grid"], lw=0.8, alpha=0.9)
    ax.grid(True, which="minor", axis="y", color=t["grid"], lw=0.5, alpha=0.5)

    red = 100.0 * (1.0 - mean[-1] / mean[0])
    ax.annotate("BC baseline\n%s km" % fmt_km(mean[0]), (xs[0], mean[0]),
                xytext=(10, 10), textcoords="offset points", color=t["sub"], fontsize=11)
    ax.scatter([xs[-1]], [mean[-1]], s=90, facecolors="none", edgecolors=t["accent"], lw=2, zorder=4)
    ax.annotate("iter %d\n%s km" % (xs[-1], fmt_km(mean[-1])), (xs[-1], mean[-1]),
                xytext=(-12, -30), textcoords="offset points", ha="right",
                color=t["accent"], fontsize=11, fontweight="bold")
    ax.text(0.98, 0.62, "\u2212%.0f%% position miss" % red, transform=ax.transAxes,
            ha="right", va="center", color=t["fg"], fontsize=15, fontweight="bold")
    ax.text(0.98, 0.52, "velocity miss %.0f \u2192 %.0f m/s" % (vv[0], vv[-1]),
            transform=ax.transAxes, ha="right", va="center", color=t["sub"], fontsize=11)
    ax.legend(loc="lower left", frameon=False, labelcolor=t["fg"])

    fig.suptitle("Neural-ODE refinement of a G&CNET", x=0.055, ha="left",
                 color=t["fg"], fontsize=17, fontweight="bold")
    fig.text(0.055, 0.915, "closed-loop final position miss \u00b7 500 held-out flights \u00b7 zoh",
             color=t["sub"], fontsize=11)
    fig.text(0.055, 0.025, "RTX 4050 laptop \u00b7 preliminary",
             color=t["sub"], fontsize=9)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.12)

    out = args.out or os.path.join(ROOT, "..", "docs", "review", "figures",
                                   "refinement-progress-%s.png" % args.theme)
    out = os.path.normpath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor=t["bg"])
    plt.close(fig)
    print("wrote %s  (iter %d, mean %s -> %s km, -%.0f%%)"
          % (out, xs[-1], fmt_km(mean[0]), fmt_km(mean[-1]), red))


if __name__ == "__main__":
    main()
