"""Step 1: find the nominal time-optimal transfer (final costate lam_f and flight time T).

Multi-start backward shooting in parallel over CPU cores; keeps the converged
solution with the SHORTEST flight time (the time-optimal one). The result is
also shipped in gcnet/nominal_solution.json, so you can skip this step.

    python scripts/01_solve_nominal.py --starts 64 --workers 8
"""
import argparse, json, os
import numpy as np
from multiprocessing import Pool
from _common import CODE, Timer
from scipy.optimize import least_squares
from gcnet.nominal import _residual
from gcnet.dynamics import X0_NOM, TOF_NOMINAL, TU, YEAR


def one(seed):
    rng = np.random.default_rng(seed)
    lam = rng.normal(size=6); lam /= np.linalg.norm(lam)
    p0 = np.concatenate([lam, [TOF_NOMINAL * rng.uniform(0.7, 1.1)]])
    try:
        r = least_squares(_residual, p0, args=(X0_NOM,), xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=150)
        return float(np.linalg.norm(r.fun)), r.x.tolist()
    except Exception:
        return 1e9, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=64)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    with Timer("multi-start nominal solve"), Pool(a.workers) as pool:
        res = pool.map(one, range(a.seed, a.seed + a.starts))
    good = sorted([(x[6], e, x) for e, x in res if e < 1e-8])
    print(f"{len(good)}/{a.starts} starts converged. Flight times found (years):",
          sorted({round(T * TU / YEAR, 3) for T, _, _ in good}))
    if not good:
        raise SystemExit("no start converged; try more --starts")
    T, e, x = good[0]
    lam = np.array(x[:6]) / np.linalg.norm(x[:6])
    out = dict(lam_f=lam.tolist(), T=T, T_years=T * TU / YEAR, residual=e,
               paper_T_years=4.62)
    path = os.path.join(CODE, "gcnet", "nominal_solution.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"saved {path}: T = {T*TU/YEAR:.4f} years (paper: 4.62)")
