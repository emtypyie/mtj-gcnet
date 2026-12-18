"""Time-margin pilot (cloud, 12-13 Dec 2026): give the transfer k = 1.05 / 1.10 x more time so
the spacecraft has spare thrust to correct errors.

How the margin is built ("design-thrust margin"): the expert is the TIME-OPTIMAL transfer for a
slightly weaker engine, GAMMA_d = g * GAMMA, with g chosen so that the nominal time of flight is
k * T_opt. The real spacecraft still has GAMMA. So the expert commands the thrust vector
u = g * t_hat (|u| = g < 1), and the network may use up to |u| = 1. Flights stop at each start's
own (longer) time T_d. Everything else (BGOE, start-state bundles, autonomous 6-input policy,
ZOH flights, Neural-ODE refinement) is unchanged, so the comparison with the k = 1.00 arm is clean.

We first tried the fixed-time minimum-energy formulation; single shooting from the saturated
time-optimal guess did not converge (residual 4e-3 to 0.18), so we used this one instead.

Differences from the main G&CNET (stated in the review note):
  * the net has a 4th output, a throttle tau = g + (1-g) tanh(o4) (see MarginNet); BC trains the
    direction with the same cosine loss as GCNet and leaves tau = g; refinement may change tau.
    (A first try with a free 3-vector output and MSE BC flew 10x worse than the control arm,
    because a few-% thrust-magnitude error is fatal over 5 years.)
This is a pilot to inform mema's open "time margin" decision, not a change of task.
"""
import numpy as np
import torch
import torch.nn as nn
from multiprocessing import Pool
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .dynamics import X_TARGET, X0_NOM, accel_free, costate_rhs, optimal_direction, GAMMA

RTOL, ATOL = 1e-10, 1e-12
R_MIN, R_MAX = 0.2, 10.0


def aug_rhs(t, y, g):
    x, lam = y[:6], y[6:]
    tt = optimal_direction(lam)
    return np.concatenate([x[3:], accel_free(x[:3], x[3:]) + g * GAMMA * tt, costate_rhs(x, lam)])


def backward(lam_f, T, g, t_eval=None):
    return solve_ivp(aug_rhs, (0.0, -T), np.concatenate([X_TARGET, lam_f]), args=(g,),
                     method="DOP853", rtol=RTOL, atol=ATOL, t_eval=t_eval)


def _resid(p, g, x0):
    lam = p[:6] / np.linalg.norm(p[:6])
    sol = backward(lam, p[6], g)
    if not sol.success:
        return np.full(7, 1e3)
    return np.concatenate([sol.y[:6, -1] - x0, [np.linalg.norm(p[:6]) - 1.0]])


def solve_nominal(g, lam_guess, T_guess, x0=X0_NOM):
    """Time-optimal nominal for thrust g*GAMMA. Returns (lam_f, T, residual)."""
    r = least_squares(_resid, np.concatenate([lam_guess, [T_guess]]), args=(g, x0),
                      xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=300)
    return r.x[:6] / np.linalg.norm(r.x[:6]), r.x[6], float(np.linalg.norm(r.fun))


def _one(args):
    lam_f_nom, T_nom, g, delta, c_max, n_samples, n_endgame, seed = args
    rng = np.random.default_rng(seed)
    lam_f = lam_f_nom * (1.0 + rng.uniform(-delta, delta, size=6))
    lam_f /= np.linalg.norm(lam_f)
    T = T_nom * (1.0 + rng.uniform(0.0, c_max))
    t_eval = np.linspace(0.0, -T, n_samples)
    if n_endgame > 0:
        # extra samples strictly inside the last 5% before the target (backward time), as bgoe.py
        t_eval = np.concatenate([t_eval, np.linspace(-0.05 * T, 0.0, n_endgame + 2)[1:-1]])
    t_eval = np.sort(t_eval)[::-1]   # decreasing, matching the backward t_span (0 -> -T)
    sol = backward(lam_f, T, g, t_eval)
    if not sol.success or sol.y.shape[1] != len(t_eval):
        return None
    y = sol.y.T[::-1]
    r = np.linalg.norm(y[:, :3], axis=1)
    if r.min() < R_MIN or r.max() > R_MAX:
        return None
    u = g * optimal_direction(y[:, 6:])
    return (y[:, :6].astype(np.float32), u.astype(np.float32), y[0, :6].astype(np.float64),
            np.float64(T))


def generate(lam_f_nom, T_nom, g, n_traj, delta, c_max=0.07, n_samples=100, seed=0, workers=None,
             n_endgame=0):
    """Same seeding rule as bgoe.generate (seed*1_000_003 + i)."""
    args = [(lam_f_nom, T_nom, g, delta, c_max, n_samples, n_endgame, seed * 1_000_003 + i)
            for i in range(n_traj)]
    with Pool(processes=workers) as pool:
        out = [o for o in pool.imap(_one, args, chunksize=16) if o is not None]
    states, u, xs, T64 = map(np.stack, zip(*out))
    return dict(states=states, u=u, x_start=xs, T64=T64)


# ---------------------------------------------------------------------------------------------
class MarginNet(nn.Module):
    """Same 6 -> 3x128 softplus body as GCNet, plus a 4th output for the throttle:
        u = d * tau,  d = out[:3]/|out[:3]|,  tau = g + (1 - g) * tanh(out[3])
    g = design-thrust ratio of the arm, so tau ranges over [2g-1, 1] and the net can use the spare
    thrust either way. The throttle row of the output layer starts at exactly zero (tau = g, the
    expert's value); BC trains only the direction (cosine loss, same as GCNet), and the
    Neural-ODE refinement is free to learn throttle corrections."""
    saturating = True

    def __init__(self, g=1.0, n_in=6, n_hidden=128, n_layers=3):
        super().__init__()
        layers, d = [], n_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, n_hidden), nn.Softplus()]
            d = n_hidden
        layers.append(nn.Linear(d, 4))
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            self.net[-1].weight[3].zero_(); self.net[-1].bias[3].zero_()
        self.register_buffer("x_mean", torch.zeros(n_in))
        self.register_buffer("x_std", torch.ones(n_in))
        self.register_buffer("g", torch.tensor(float(g)))

    def set_normalisation(self, mean, std):
        self.x_mean.copy_(torch.as_tensor(mean, dtype=self.x_mean.dtype))
        self.x_std.copy_(torch.as_tensor(std, dtype=self.x_std.dtype))

    def raw(self, x):
        return self.net((x - self.x_mean) / self.x_std)

    def head(self, out):
        d = out[..., :3] / out[..., :3].norm(dim=-1, keepdim=True).clamp_min(1e-12)
        tau = self.g + (1.0 - self.g) * torch.tanh(out[..., 3:4])
        return d * tau

    def direction(self, x):
        out = self.raw(x)
        return out[..., :3] / out[..., :3].norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def forward(self, x):
        return self.head(self.raw(x))

    def linear_layers(self):
        return [m for m in self.net if isinstance(m, nn.Linear)]


def train_bc(states, targets, model, loss="mse", epochs=200, batch_size=4096, lr=8e-4, seed=0,
             log=print, patience=10, keep_norm=False):
    """BC for either net. loss "mse" (MarginNet, thrust vector) or "cos" (GCNet, unit direction).
    Same Adam + plateau schedule as gcnet/train.py, best by validation loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device
    X, Y = torch.as_tensor(states).to(dev), torch.as_tensor(targets).to(dev)
    idx = rng.permutation(len(X))
    nv = int(0.2 * len(X))
    vi, ti = idx[:nv], idx[nv:]
    if not keep_norm:
        model.set_normalisation(X[ti].mean(0), X[ti].std(0))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=patience)

    fwd = model.direction if isinstance(model, MarginNet) else model

    def L(p, y):
        return ((p - y) ** 2).sum(1).mean() if loss == "mse" else (1 - (p * y).sum(1)).mean()

    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        perm = ti[rng.permutation(len(ti))]
        for b in range(0, len(perm), batch_size):
            j = perm[b:b + batch_size]
            l = L(fwd(X[j]), Y[j])
            opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = L(fwd(X[vi]), Y[vi]).item()
        sched.step(vl)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 25 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:4d} val {loss} {vl:.3e} lr {opt.param_groups[0]['lr']:.1e}")
        if opt.param_groups[0]["lr"] < 1e-8:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def from_gcnet(gc, g):
    """MarginNet warm-started from a trained GCNet: same body and normalisation, direction rows
    copied, throttle row zero (tau = g)."""
    m = MarginNet(g=g)
    with torch.no_grad():
        for a, b in zip(m.linear_layers()[:-1], gc.linear_layers()[:-1]):
            a.weight.copy_(b.weight); a.bias.copy_(b.bias)
        la, lb = m.linear_layers()[-1], gc.linear_layers()[-1]
        la.weight[:3].copy_(lb.weight); la.bias[:3].copy_(lb.bias)
        m.x_mean.copy_(gc.x_mean); m.x_std.copy_(gc.x_std)
    return m
