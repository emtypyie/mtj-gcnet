"""Check whether a shorter time-optimal transfer than our nominal exists (5.39 yr vs paper 4.62 yr).

Every Pontryagin extremal that ends at the target is fixed by its final costate
lam_f (a point on the unit 6-sphere) and its flight time T. So a global search
over extremals is a search over lam_f: integrate state + costate backwards from
the target for many random lam_f (batched torch RK4), record how close each one
passes to the nominal start state X0_NOM and when, then polish the closest
passes with the exact scipy shooting residual (gcnet.nominal._residual).

Optional extra: --gamma-sweep continues the nominal solution in thrust
acceleration to show how T depends on Gamma.

    python scripts/17_check_nominal_tof.py --samples 200000 --refine 12
    python scripts/17_check_nominal_tof.py --samples 0 --gamma-sweep

CPU only. 200k samples take about 6.5 min on 4 cores; each polish 1-3 min.
Results of the 12 Dec 2026 run: docs/review/2026-12-12-nominal-tof-check.md
"""
import argparse, json, os
import numpy as np
from multiprocessing import Pool
from _common import CODE, Timer
from scipy.optimize import least_squares
import gcnet.dynamics as D
from gcnet.nominal import _residual


def backward_scan(n, seed, t_max=40.0, h=0.01, chunk=50000):
    import torch
    torch.set_default_dtype(torch.float64)
    O, G = D.OMEGA, D.GAMMA

    def rhs(y):
        r, v, lr, lv = y[:, 0:3], y[:, 3:6], y[:, 6:9], y[:, 9:12]
        rn = r.norm(dim=1, keepdim=True)
        z = torch.zeros_like(r[:, :1])
        a = (-r / rn**3 + torch.cat([2*O*v[:, 1:2] + O**2*r[:, 0:1],
                                     -2*O*v[:, 0:1] + O**2*r[:, 1:2], z], 1)
             - G * lv / lv.norm(dim=1, keepdim=True))
        lvr = (lv * r).sum(1, keepdim=True)
        dlr = lv/rn**3 - 3*lvr*r/rn**5 - O**2*torch.cat([lv[:, 0:1], lv[:, 1:2], z], 1)
        dlv = -lr - torch.cat([-2*O*lv[:, 1:2], 2*O*lv[:, 0:1], z], 1)
        return torch.cat([v, a, dlr, dlv], 1)

    g = torch.Generator().manual_seed(seed)
    x0 = torch.tensor(D.X0_NOM)
    out_lam, out_d, out_t = [], [], []
    for c0 in range(0, n, chunk):
        B = min(chunk, n - c0)
        lam = torch.randn(B, 6, generator=g); lam /= lam.norm(dim=1, keepdim=True)
        y = torch.cat([torch.tensor(D.X_TARGET).expand(B, 6), lam], 1)
        best = torch.full((B,), 1e9); bt = torch.zeros(B)
        for k in range(1, int(t_max / h) + 1):
            k1 = rhs(y); k2 = rhs(y - h/2*k1); k3 = rhs(y - h/2*k2); k4 = rhs(y - h*k3)
            y = y - h/6*(k1 + 2*k2 + 2*k3 + k4)
            d = (y[:, :6] - x0).norm(dim=1)       # AU and VU, unweighted
            m = d < best
            best = torch.where(m, d, best); bt = torch.where(m, torch.full_like(bt, k*h), bt)
        out_lam.append(lam.numpy()); out_d.append(best.numpy()); out_t.append(bt.numpy())
    return np.concatenate(out_lam), np.concatenate(out_d), np.concatenate(out_t)


def polish(args):
    lam, T0 = args
    r = least_squares(_residual, np.r_[lam, T0], args=(D.X0_NOM,),
                      xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=250)
    return float(np.linalg.norm(r.fun)), float(r.x[6]), float(T0)


def gamma_sweep():
    sol = json.load(open(os.path.join(CODE, "gcnet", "nominal_solution.json")))
    p = np.r_[sol["lam_f"], sol["T"]]
    g0 = D.GAMMA
    print("Gamma (mm/s^2)  T (yr)  residual")
    for s in np.arange(1.0, 1.26, 0.025):
        D.GAMMA = g0 * s                     # dynamics reads the module global at call time
        r = least_squares(_residual, p, args=(D.X0_NOM,), xtol=1e-12, ftol=1e-12,
                          gtol=1e-12, max_nfev=100)
        p = r.x
        print(f"{0.1*s:.4f}          {p[6]*D.TU/D.YEAR:.4f}  {np.linalg.norm(r.fun):.1e}", flush=True)
    D.GAMMA = g0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--refine", type=int, default=12, help="closest passes to polish")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--gamma-sweep", action="store_true")
    a = ap.parse_args()
    if a.samples > 0:
        with Timer(f"backward scan, {a.samples} final costates"):
            lam, d, t = backward_scan(a.samples, a.seed)
        o = np.argsort(d)[:a.refine]
        print("closest passes (distance in AU/VU, time in yr):",
              [(round(float(d[i]), 4), round(float(t[i])*D.TU/D.YEAR, 3)) for i in o])
        with Timer("polish"), Pool(a.workers) as pool:
            res = pool.map(polish, [(lam[i], t[i]) for i in o])
        for e, T, T0 in res:
            print(f"start {T0*D.TU/D.YEAR:.3f} yr -> residual {e:.1e}, T {T*D.TU/D.YEAR:.4f} yr")
        good = sorted({round(T*D.TU/D.YEAR, 4) for e, T, _ in res if e < 1e-8})
        print("converged flight times (yr):", good, "| paper: 4.62")
    if a.gamma_sweep:
        gamma_sweep()
