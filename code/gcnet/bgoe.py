"""Backward Generation of Optimal Examples (Izzo & Ozturk 2002.09063; Origer & Izzo 2404.16908).

Start from the nominal final costate lam_f*, perturb it, and integrate state +
costate backwards from the target. Every such trajectory is time-optimal and ends
exactly at the target, so no optimisation is needed per sample.

Runs in parallel over CPU cores (multiprocessing, works on Windows and Linux).
"""
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp

from .dynamics import X_TARGET, augmented_rhs, optimal_direction

RTOL, ATOL = 1e-10, 1e-12
R_MIN, R_MAX = 0.2, 10.0        # AU, discard trajectories that dive into the Sun or escape


def _one(args):
    lam_f_nom, T_nom, delta, c_max, n_samples, seed, n_endgame = args
    rng = np.random.default_rng(seed)
    lam_f = lam_f_nom * (1.0 + rng.uniform(-delta, delta, size=6))
    lam_f /= np.linalg.norm(lam_f)
    T = T_nom * (1.0 + rng.uniform(0.0, c_max))
    t_eval = np.linspace(0.0, -T, n_samples)
    if n_endgame > 0:
        # extra samples strictly inside the last 5% before the target (backward time)
        t_eval = np.concatenate([t_eval,
                                 np.linspace(-0.05 * T, 0.0, n_endgame + 2)[1:-1]])
    t_eval = np.sort(t_eval)[::-1]   # decreasing, matching the backward t_span (0 -> -T)
    n_expected = len(t_eval)
    sol = solve_ivp(augmented_rhs, (0.0, -T), np.concatenate([X_TARGET, lam_f]),
                    method="DOP853", rtol=RTOL, atol=ATOL, t_eval=t_eval)
    if not sol.success or sol.y.shape[1] != n_expected:
        return None
    y = sol.y.T[::-1]                      # forward time order: start -> target
    r = np.linalg.norm(y[:, :3], axis=1)
    if r.min() < R_MIN or r.max() > R_MAX:
        return None
    states = y[:, :6].astype(np.float32)
    dirs = optimal_direction(y[:, 6:]).astype(np.float32)
    time_to_go = (-sol.t[::-1]).astype(np.float32)  # T at start -> 0 at target
    lam0 = y[0, 6:].astype(np.float64)   # costate at the start (forward t = 0)
    x_start = y[0, :6].astype(np.float64)  # exact start state (float64)
    return states, dirs, time_to_go, np.float32(T), lam_f.astype(np.float32), lam0, x_start, np.float64(T)


def generate(lam_f_nom, T_nom, n_traj, delta, c_max=0.07, n_samples=100,
             seed=0, workers=None, chunksize=16, n_endgame=0):
    """Returns dict of arrays. states: (N, n_samples [+ n_endgame], 6); dirs: (N, ..., 3)."""
    args = [(lam_f_nom, T_nom, delta, c_max, n_samples, seed * 1_000_003 + i, n_endgame)
            for i in range(n_traj)]
    with Pool(processes=workers) as pool:
        out = [o for o in pool.imap(_one, args, chunksize=chunksize) if o is not None]
    states, dirs, ttg, T, lam, lam0, xs, T64 = map(np.stack, zip(*out))
    return dict(states=states, dirs=dirs, time_to_go=ttg, T=T, lam_f=lam, lam_start=lam0,
                x_start=xs, T64=T64,
                delta=np.float32(delta), n_requested=np.int64(n_traj))
