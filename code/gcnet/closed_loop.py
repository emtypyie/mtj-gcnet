"""Fly the spacecraft with the network in the loop, many trajectories at once (PyTorch).

Fixed-step RK4. Two control modes:
  * "continuous": the network is called at every RK4 stage (what Origer & Izzo do,
    with heyoka, Eq. 21 of 2404.16908);
  * "zoh": the network is called once per control interval and its output is held
    (zero-order hold), which is how a real accelerator would run. Use this for the
    MTJ experiments.
Each flight is stopped at its own optimal time of flight T and the final position
and velocity errors to the target are reported.
"""
import math
import torch

from . import dynamics as D


def _accel_free(x):
    r, v = x[:, :3], x[:, 3:]
    rn = r.norm(dim=1, keepdim=True)
    a = -r / rn**3
    O = D.OMEGA
    extra = torch.stack([2 * O * v[:, 1] + O**2 * r[:, 0],
                         -2 * O * v[:, 0] + O**2 * r[:, 1],
                         torch.zeros_like(r[:, 2])], dim=1)
    return a + extra


def _rhs(x, u):
    return torch.cat([x[:, 3:], _accel_free(x) + D.GAMMA * u], dim=1)


def fly_diff(policy, x0, T, dt=0.01, mode="continuous", control_dt=None, record_every=0):
    """Same as fly() but keeps the autograd graph, so a loss on the final state can be
    back-propagated into the policy's weights (Neural-ODE refinement, gcnet/refine.py).

    policy: callable (B,6)->(B,3) unit vectors. x0: (B,6). T: (B,) flight times.

    Integrates every flight with step dt until its own T (last step shortened).
    Returns dict with final states, errors (km, m/s) and optional trajectory record.
    """
    x = x0.clone()
    B = x.shape[0]
    t = torch.zeros(B, dtype=x.dtype, device=x.device)
    n_steps = int(math.ceil(T.max().item() / dt))
    u_hold = policy(x) if mode == "zoh" else None
    next_ctrl = torch.zeros_like(t) + (control_dt or dt)
    rec = []
    for k in range(n_steps):
        h = torch.clamp(T - t, min=0.0, max=dt)          # per-flight step, 0 when done
        if not torch.any(h > 0):
            break
        hb = h[:, None]
        if mode == "continuous":
            k1 = _rhs(x, policy(x))
            k2 = _rhs(x + 0.5 * hb * k1, policy(x + 0.5 * hb * k1))
            k3 = _rhs(x + 0.5 * hb * k2, policy(x + 0.5 * hb * k2))
            k4 = _rhs(x + hb * k3, policy(x + hb * k3))
        else:
            k1 = _rhs(x, u_hold)
            k2 = _rhs(x + 0.5 * hb * k1, u_hold)
            k3 = _rhs(x + 0.5 * hb * k2, u_hold)
            k4 = _rhs(x + hb * k3, u_hold)
        x = x + hb / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h
        if mode == "zoh":
            due = t >= next_ctrl - 1e-12
            if torch.any(due):
                u_new = policy(x)
                u_hold = torch.where(due[:, None], u_new, u_hold)
                next_ctrl = torch.where(due, next_ctrl + control_dt, next_ctrl)
        if record_every and k % record_every == 0:
            rec.append(x.cpu().clone())
    target = torch.as_tensor(D.X_TARGET, dtype=x.dtype, device=x.device)
    pos_err_km = (x[:, :3] - target[:3]).norm(dim=1) * D.AU / 1e3
    vel_err_ms = (x[:, 3:] - target[3:]).norm(dim=1) * D.VU
    diverged = ~torch.isfinite(pos_err_km)
    out = dict(x_final=x, pos_err_km=pos_err_km, vel_err_ms=vel_err_ms, diverged=diverged)
    if rec:
        out["trajectory"] = torch.stack(rec, 1)
    return out


fly = torch.no_grad()(fly_diff)
fly.__doc__ = "No-grad closed-loop flights. " + (fly_diff.__doc__ or "")


def summarise(res, tol_pos_km=None, tol_vel_ms=None):
    p, v = res["pos_err_km"].cpu(), res["vel_err_ms"].cpu()
    ok = torch.isfinite(p)
    s = {
        "n": int(p.numel()),
        "diverged": int((~ok).sum()),
        "pos_err_km_mean": float(p[ok].mean()), "pos_err_km_median": float(p[ok].median()),
        "pos_err_km_p95": float(p[ok].quantile(0.95)),
        "vel_err_ms_mean": float(v[ok].mean()), "vel_err_ms_median": float(v[ok].median()),
        "vel_err_ms_p95": float(v[ok].quantile(0.95)),
    }
    if tol_pos_km is not None and tol_vel_ms is not None:
        s["success_rate"] = float(((p <= tol_pos_km) & (v <= tol_vel_ms) & ok).float().mean())
    return s


def _costate_rhs(x, lam):
    r = x[:, :3]
    lr, lv = lam[:, :3], lam[:, 3:]
    rn = r.norm(dim=1, keepdim=True)
    lvr = (lv * r).sum(1, keepdim=True)
    O = D.OMEGA
    z = torch.zeros_like(lv[:, 2])
    dlr = lv / rn**3 - 3 * lvr * r / rn**5 - O**2 * torch.stack([lv[:, 0], lv[:, 1], z], 1)
    dlv = -lr - torch.stack([-2 * O * lv[:, 1], 2 * O * lv[:, 0], z], 1)
    return dlr, dlv


@torch.no_grad()
def fly_expert(x0, lam0, T, dt=0.01):
    """Integrator check: fly with the exact optimal control from the costates (same RK4)."""
    def f(y):
        x, lam = y[:, :6], y[:, 6:]
        u = -lam[:, 3:] / lam[:, 3:].norm(dim=1, keepdim=True)
        dlr, dlv = _costate_rhs(x, lam)
        return torch.cat([_rhs(x, u), dlr, dlv], 1)
    y = torch.cat([x0, lam0], 1)
    t = torch.zeros_like(T)
    for _ in range(int(math.ceil(T.max().item() / dt))):
        h = torch.clamp(T - t, min=0.0, max=dt)[:, None]
        k1 = f(y); k2 = f(y + 0.5 * h * k1); k3 = f(y + 0.5 * h * k2); k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h[:, 0]
    target = torch.as_tensor(D.X_TARGET, dtype=y.dtype, device=y.device)
    x = y[:, :6]
    return dict(x_final=x, pos_err_km=(x[:, :3] - target[:3]).norm(dim=1) * D.AU / 1e3,
                vel_err_ms=(x[:, 3:] - target[3:]).norm(dim=1) * D.VU,
                diverged=~torch.isfinite(x[:, 0]))
