"""Nominal-trajectory check against Origer & Izzo 2404.16908 (single start state).

The paper reports, on the single nominal trajectory:
  BC net 1,241,662 km  ->  refined net 2,991 km.
Our nominal time of flight is 5.39 yr vs the paper's 4.62 yr (an unresolved constant
mismatch), so the absolute numbers are NOT directly comparable -- only our own before/after.

Steps:
  1. Fly X0_NOM for the solved nominal T with each checkpoint, zoh and continuous, dt 0.01.
  2. Refine the BC net on that single trajectory only (batch 1, pool = that start, n_val 0)
     and report before/after. Saves runs/<run>/gcnet_refined_singletraj.pt.

    python scripts/10_nominal_check.py --run baseline
    python scripts/10_nominal_check.py --run baseline --iterations 300 --optimizer linesearch
"""
import argparse
import json
import os

import numpy as np
import torch

from _common import run_dir, CODE
from gcnet import dynamics as D
from gcnet.config import RefineConfig, FlightConfig
from gcnet.model import GCNet
from gcnet.train import pick_device
from gcnet.closed_loop import fly, summarise
from gcnet.refine import refine


def load(path, dev):
    ck = torch.load(path, map_location=dev)
    m = GCNet()
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval()


def fly_single(model, dev, mode, dt, control_dt):
    x0 = torch.as_tensor(D.X0_NOM, dtype=torch.float32, device=dev)[None, :]
    T = torch.as_tensor([NOM_T], dtype=torch.float32, device=dev)
    s = summarise(fly(model, x0, T, dt=dt, mode=mode, control_dt=control_dt))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--device", default=None)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--optimizer", default="linesearch", choices=["linesearch", "adam"])
    ap.add_argument("--lr", type=float, default=3e-7)
    ap.add_argument("--ls-step0", type=float, default=1e-4)
    a = ap.parse_args()

    dev = torch.device(a.device) if a.device else pick_device()
    run = run_dir(a.run)
    lib = json.load(open(os.path.join(CODE, "gcnet", "nominal_solution.json")))
    print("nominal T = %.4f yr (nd %.4f)  |  paper T = %.2f yr  -> not directly comparable"
          % (lib["T_years"], lib["T"], lib["paper_T_years"]))
    control_dt = FlightConfig().control_dt

    print("\n[1] single nominal trajectory, dt %.3f" % a.dt)
    print("%-24s %-11s %14s %14s %12s" % ("checkpoint", "mode", "pos_mean_km", "pos_median_km", "vel_ms"))
    for name in ("gcnet_ideal.pt", "gcnet_refined.pt", "gcnet_refined2.pt"):
        p = os.path.join(run, name)
        if not os.path.exists(p):
            print("%-24s (missing)" % name)
            continue
        m = load(p, dev)
        for mode in ("zoh", "continuous"):
            s = fly_single(m, dev, mode, a.dt, control_dt)
            print("%-24s %-11s %14.1f %14.1f %12.1f"
                  % (name, mode, s["pos_err_km_mean"], s["pos_err_km_median"], s["vel_err_ms_mean"]))

    print("\n[2] refine the BC net on this single trajectory only (batch 1, pool = 1 start)")
    cfg = RefineConfig(iterations=a.iterations, optimizer=a.optimizer, lr=a.lr,
                       ls_step0=a.ls_step0, dt=a.dt, batch_flights=1, n_val=0,
                       val_every=max(1, a.iterations // 15), mode="zoh")
    model = load(os.path.join(run, "gcnet_ideal.pt"), dev)
    model, hist = refine(model, D.X0_NOM[None, :].copy(), np.array([NOM_T]), cfg,
                         FlightConfig(), dev)
    best = int(np.nanargmin(hist[:, 2]))
    b, n = hist[0], hist[best]
    print("single-traj refinement: iter %d  pos %.0f -> %.0f km (median %.0f -> %.0f), "
          "vel %.1f -> %.1f m/s"
          % (int(n[0]), b[2], n[2], b[3], n[3], b[4], n[4]))
    out = os.path.join(run, "gcnet_refined_singletraj.pt")
    model = model.float()
    torch.save({"state_dict": model.state_dict(), "init": "gcnet_ideal.pt",
                "single_trajectory": True, "nominal_T": NOM_T}, out)
    print("saved", out)
    print("\nafter single-traj refinement:")
    print("%-24s %-11s %14s %14s %12s" % ("checkpoint", "mode", "pos_mean_km", "pos_median_km", "vel_ms"))
    for mode in ("zoh", "continuous"):
        s = fly_single(model, dev, mode, a.dt, control_dt)
        print("%-24s %-11s %14.1f %14.1f %12.1f"
              % ("singletraj", mode, s["pos_err_km_mean"], s["pos_err_km_median"], s["vel_err_ms_mean"]))


if __name__ == "__main__":
    _lib = json.load(open(os.path.join(CODE, "gcnet", "nominal_solution.json")))
    NOM_T = float(_lib["T"])
    main()
