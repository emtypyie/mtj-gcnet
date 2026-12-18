"""Make review figures for a training run from its train_history.csv.

    python scripts/07_make_report_figures.py --run baseline
Writes training_curves.png (loss + LR schedule) into docs/review/figures/.
These are the "screenshots" attached to the review log; the closed-loop
diagnostics (scatter, trajectories, closest approach) are produced by
scripts/06_diagnose.py and copied in separately.
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import run_dir, CODE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--out", default=os.path.join(CODE, "..", "docs", "review", "figures"))
    a = ap.parse_args()

    r = run_dir(a.run)
    h = np.loadtxt(os.path.join(r, "train_history.csv"), delimiter=",", skiprows=1)
    ep, tr, va, lr = h[:, 0], h[:, 1], h[:, 2], h[:, 3]

    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))

    ax[0].semilogy(ep, tr, lw=1.2, label="train (delta-mixed)")
    ax[0].semilogy(ep, va, lw=1.2, label="val (delta-mixed 80/20)")
    ax[0].axvline(ep[-1], color="0.6", ls=":", lw=1)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("cosine loss (log)")
    ax[0].set_title("Behavioural cloning - %s (%d epochs)" % (a.run, int(ep[-1]) + 1))
    ax[0].legend()
    ax[0].grid(True, which="both", alpha=0.3)

    ax[1].semilogy(ep, lr, color="C2", lw=1.2)
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("learning rate (log)")
    ax[1].set_title("LR schedule (ReduceLROnPlateau)")
    ax[1].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    p = os.path.join(a.out, "training_curves.png")
    fig.savefig(p, dpi=130)
    print("wrote %s" % p)
    print("epochs=%d final_train=%.3e best_val=%.3e final_lr=%.2e"
          % (int(ep[-1]) + 1, tr[-1], va.min(), lr[-1]))


if __name__ == "__main__":
    main()
