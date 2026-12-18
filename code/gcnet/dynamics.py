"""Time-optimal low-thrust transfer in a rotating frame (Origer & Izzo, arXiv 2404.16908).

Everything is non-dimensional: length unit = 1 AU, time unit = sqrt(AU^3 / mu_sun)
(about 58.13 days), so mu = 1.

State  x  = [x, y, z, vx, vy, vz]            (rotating frame, z-axis = rotation axis)
Costate l = [lrx, lry, lrz, lvx, lvy, lvz]
Control: unit thrust direction t, constant thrust acceleration GAMMA.
Pontryagin's principle gives the optimal direction t* = -lv / |lv|.
"""
import numpy as np

# ---- physical constants -------------------------------------------------
AU = 1.495978707e11            # m
MU_SUN = 1.32712440018e20      # m^3/s^2
TU = np.sqrt(AU**3 / MU_SUN)   # s, time unit (~58.13 days)
VU = AU / TU                   # m/s, velocity unit (~29.78 km/s)
ACC_U = AU / TU**2             # m/s^2, acceleration unit
YEAR = 365.25 * 86400.0

# ---- problem constants (Table 1 of 2404.16908) --------------------------
R_TARGET = 1.3                          # AU, radius of the target circular orbit
OMEGA = np.sqrt(1.0 / R_TARGET**3)      # frame rotation rate (nd)
GAMMA = 0.1e-3 / ACC_U                  # 0.1 mm/s^2 thrust acceleration (nd)
TOF_NOMINAL = 4.62 * YEAR / TU          # paper's nominal time of flight (nd); only an initial guess.
                                        # Our solver gives 5.392 yr (see docs/review/2026-12-12-nominal-tof-check.md)

R0_NOM = np.array([-1.1874388, -3.0578396, 0.3569406])           # AU
V0_NOM = np.array([-48.17e3, 18.30e3, 0.64e3]) / VU              # nd
X0_NOM = np.concatenate([R0_NOM, V0_NOM])
X_TARGET = np.array([R_TARGET, 0, 0, 0, 0, 0], dtype=float)


def accel_free(r, v):
    """Gravity + centrifugal + Coriolis in the rotating frame (no thrust)."""
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    a = -r / rn**3
    a = a + np.stack([2 * OMEGA * v[..., 1] + OMEGA**2 * r[..., 0],
                      -2 * OMEGA * v[..., 0] + OMEGA**2 * r[..., 1],
                      np.zeros_like(r[..., 2])], axis=-1)
    return a


def state_rhs(x, t_hat):
    r, v = x[..., :3], x[..., 3:]
    return np.concatenate([v, accel_free(r, v) + GAMMA * t_hat], axis=-1)


def hamiltonian(x, lam, lam0=0.0):
    """H = lr.v + lv.(a_free + GAMMA t*) + lam0, with t* = -lv/|lv|."""
    r, v = x[..., :3], x[..., 3:]
    lr, lv = lam[..., :3], lam[..., 3:]
    return (np.sum(lr * v, -1) + np.sum(lv * accel_free(r, v), -1)
            - GAMMA * np.linalg.norm(lv, axis=-1) + lam0)


def costate_rhs(x, lam):
    """dlam/dt = -dH/dx (derived by hand, checked numerically in tests)."""
    r = x[..., :3]
    lr, lv = lam[..., :3], lam[..., 3:]
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    lv_dot_r = np.sum(lv * r, -1, keepdims=True)
    # -dH/dr
    dlr = (lv / rn**3 - 3 * lv_dot_r * r / rn**5
           - OMEGA**2 * np.stack([lv[..., 0], lv[..., 1], np.zeros_like(lv[..., 2])], -1))
    # -dH/dv
    dlv = -lr - np.stack([-2 * OMEGA * lv[..., 1], 2 * OMEGA * lv[..., 0],
                          np.zeros_like(lv[..., 2])], -1)
    return np.concatenate([dlr, dlv], -1)


def optimal_direction(lam):
    lv = lam[..., 3:]
    return -lv / np.linalg.norm(lv, axis=-1, keepdims=True)


def augmented_rhs(t, y):
    """Combined state + costate ODE for scipy (y has 12 entries)."""
    x, lam = y[:6], y[6:]
    return np.concatenate([state_rhs(x, optimal_direction(lam)), costate_rhs(x, lam)])
