"""Solve the nominal time-optimal transfer by backward shooting.

Every trajectory that satisfies Pontryagin's conditions and ends at the target
(r = R i, v = 0, where gravity and frame forces cancel) can be produced by
integrating state + costate *backwards* from the target, starting from some
final costate lam_f. Free final time requires H(t_f) = 0, which here just
sets the cost multiplier lam0 = GAMMA * |lv_f| > 0, so any lam_f is admissible.

So the nominal solution is the (lam_f, T) that, integrated backwards for a
time T, lands exactly on the nominal start state X0_NOM. 6 equations
(position + velocity), 6 unknowns (lam_f on the unit sphere: 5, plus T).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .dynamics import X_TARGET, X0_NOM, TOF_NOMINAL, augmented_rhs

RTOL, ATOL = 1e-11, 1e-12


def propagate_backward(lam_f, T, n_samples=None):
    """Integrate from the target backwards for duration T. Returns solve_ivp result
    with time running from T (target) to 0 (start) re-expressed as forward time."""
    y_f = np.concatenate([X_TARGET, lam_f])
    t_eval = None if n_samples is None else np.linspace(0.0, -T, n_samples)
    sol = solve_ivp(augmented_rhs, (0.0, -T), y_f, method="DOP853",
                    rtol=RTOL, atol=ATOL, t_eval=t_eval)
    return sol


def _residual(p, x0_target):
    lam_f = p[:6] / np.linalg.norm(p[:6])
    T = p[6]
    sol = propagate_backward(lam_f, T)
    y0 = sol.y[:, -1]
    res = y0[:6] - x0_target
    return np.concatenate([res, [np.linalg.norm(p[:6]) - 1.0]])


def solve_nominal(x0=X0_NOM, T_guess=TOF_NOMINAL, n_starts=200, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        lam = rng.normal(size=6)
        lam /= np.linalg.norm(lam)
        p0 = np.concatenate([lam, [T_guess * rng.uniform(0.8, 1.2)]])
        try:
            r = least_squares(_residual, p0, args=(x0,), xtol=1e-14, ftol=1e-14,
                              gtol=1e-14, max_nfev=200)
        except Exception:
            continue
        err = np.linalg.norm(r.fun)
        if best is None or err < best[0]:
            best = (err, r.x)
            if verbose:
                print(f"start {k}: residual {err:.2e}, T = {r.x[6]:.4f}")
        if err < 1e-9:
            break
    err, p = best
    lam_f = p[:6] / np.linalg.norm(p[:6])
    return lam_f, p[6], err
