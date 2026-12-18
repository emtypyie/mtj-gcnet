"""Build the paper figure set for the ideal baseline + refinement.

    python scripts/08_make_paper_figures.py --run baseline

Writes clean, publication-style PNGs into docs/paper/figures/:
  fig1-training.png              BC cosine loss (train/val) + LR schedule
  fig2-refinement.png            Neural-ODE refinement: val miss + velocity vs iteration
  fig3-closedloop-hist.png       closed-loop final position miss, continuous vs zoh
  fig4-openloop-vs-closedloop.png  RQ1 preview (copied from diagnostics)
  fig5-trajectories-zoh.png      flown vs expert sample trajectories (copied)
  fig6-closest-approach-zoh.png  approach to target (copied)
Preliminary: figures 2-6 are regenerated as the run/refinement progresses.
"""
import argparse
import os
import re
import shutil

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import run_dir, CODE

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "figure.dpi": 200, "savefig.dpi": 200, "axes.grid": True,
    "grid.alpha": 0.3, "legend.fontsize": 9, "figure.autolayout": True,
})

ITER_RE = re.compile(
    r"iter\s+(\d+)\s+loss\s+([0-9.eE+\-]+)\s+\|\s+val pos mean\s+([0-9.eE+\-]+)\s+km "
    r"median\s+([0-9.eE+\-]+)\s+km\s+\|\s+vel mean\s+([0-9.eE+\-]+)\s+m/s")
BEFORE_RE = re.compile(
    r"before refinement: val pos mean\s+([0-9.eE+\-]+)\s+km,\s+median\s+([0-9.eE+\-]+)\s+km,"
    r"\s+vel mean\s+([0-9.eE+\-]+)\s+m/s")


def fig_training(run, out):
    h = np.loadtxt(os.path.join(run, "train_history.csv"), delimiter=",", skiprows=1)
    ep, tr, va, lr = h[:, 0], h[:, 1], h[:, 2], h[:, 3]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(ep, tr, lw=1.2, label="train")
    ax[0].semilogy(ep, va, lw=1.2, label="validation (80/20)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cosine loss")
    ax[0].set_title("Behavioural cloning (%d epochs)" % (int(ep[-1]) + 1))
    ax[0].legend()
    ax[1].semilogy(ep, lr, color="C2", lw=1.2)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("learning rate")
    ax[1].set_title("plateau schedule")
    p = os.path.join(out, "fig1-training.png")
    fig.savefig(p); plt.close(fig); print("wrote", p)


def _read_history(path):
    try:
        a = np.loadtxt(path, delimiter=",", skiprows=1)
    except (OSError, ValueError):
        return None
    if a.ndim == 1:
        a = a[None, :]
    return a if a.size else None


def fig_refinement(run, out):
    stage1 = _read_history(os.path.join(run, "refine_history_stage1.csv"))
    hist = _read_history(os.path.join(run, "refine_history.csv"))
    parts, offset = [], 0
    for arr in (stage1, hist):
        if arr is None:
            continue
        parts.append((arr, offset))
        offset = int(arr[-1, 0]) + 1
    if not parts:
        print("no refinement history, skipping fig2")
        return
    it, mean, med, vel = [], [], [], []
    for arr, off in parts:
        it += (arr[:, 0] + off).tolist(); mean += arr[:, 2].tolist()
        med += arr[:, 3].tolist(); vel += arr[:, 4].tolist()
    it = np.array(it); mean = np.array(mean); med = np.array(med); vel = np.array(vel)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(it, mean, "o-", ms=4, label="mean")
    ax[0].semilogy(it, med, "s-", ms=4, label="median")
    ax[0].set_xlabel("refinement iteration"); ax[0].set_ylabel("final position miss (km)")
    ax[0].set_title("closed-loop miss through Neural-ODE refinement")
    ax[0].legend()
    ax[1].plot(it, vel, "o-", ms=4, color="C3")
    ax[1].set_xlabel("refinement iteration"); ax[1].set_ylabel("final velocity miss (m/s)")
    ax[1].set_title("velocity miss")
    best = int(np.argmin(mean))
    fig.suptitle("start %.2fM km -> best %.0fk km at iter %d"
                 % (mean[0] / 1e6, mean[best] / 1e3, it[best]), fontsize=12)
    p = os.path.join(out, "fig2-refinement.png")
    fig.savefig(p); plt.close(fig); print("wrote", p)


def fig_closedloop(run, out):
    cont = np.loadtxt(os.path.join(run, "flight_errors_continuous.csv"),
                      delimiter=",", skiprows=1)
    zoh = np.loadtxt(os.path.join(run, "flight_errors_zoh.csv"), delimiter=",", skiprows=1)
    series = [("BC, continuous", cont[:, 0] / 1e3, "C0"),
              ("BC, zoh", zoh[:, 0] / 1e3, "C1")]
    ref = os.path.join(run, "flight_errors_zoh_gcnet_refined.csv")
    if os.path.exists(ref):
        series.append(("refined, zoh", np.loadtxt(ref, delimiter=",", skiprows=1)[:, 0] / 1e3, "C2"))
    allv = np.concatenate([s[1] for s in series])
    bins = np.logspace(np.log10(max(allv.min(), 1e-1)), np.log10(allv.max()), 36)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for label, v, col in series:
        ax.hist(v, bins=bins, alpha=0.55, color=col,
                label="%s (median %.2f Mkm)" % (label, np.median(v) / 1e3))
        ax.axvline(np.median(v), color=col, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("final position miss (thousand km)")
    ax.set_ylabel("flights")
    ax.set_title("Closed-loop final position miss (500 flights, dt 0.01)")
    ax.legend(fontsize=8)
    p = os.path.join(out, "fig3-closedloop-hist.png")
    fig.savefig(p); plt.close(fig); print("wrote", p)


def copy_diag(run, out):
    src = os.path.join(run, "diagnostics")
    for a, b in [("scatter_zoh.png", "fig4-openloop-vs-closedloop.png"),
                 ("sample_trajectories_zoh.png", "fig5-trajectories-zoh.png"),
                 ("closest_approach_zoh.png", "fig6-closest-approach-zoh.png")]:
        s = os.path.join(src, a)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(out, b)); print("copied", b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--out", default=os.path.join(CODE, "..", "docs", "paper", "figures"))
    a = ap.parse_args()
    run = run_dir(a.run)
    os.makedirs(a.out, exist_ok=True)
    fig_training(run, a.out)
    fig_refinement(run, a.out)
    fig_closedloop(run, a.out)
    copy_diag(run, a.out)


if __name__ == "__main__":
    main()
