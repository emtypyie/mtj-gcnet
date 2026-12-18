"""Robustness pilots (cloud, 12-13 Dec 2026): shared tools.

* fly_tv: ZOH closed-loop flight like closed_loop.fly_diff, but the policy is called as
  policy(x, time_to_go). Time-optimal GCNets ignore time_to_go; the time-margin MarginNet uses it.
* NoisyPolicy: flies every flight on its OWN multiplicative weight-noise draw
  W_eff = W * (1 + sigma * z), z ~ N(0,1), fixed for the whole flight (torch.bmm). Biases are
  left exact (they sit in the digital periphery on the chip). One draw per flight means the
  flight statistics are the same as flying many chips once each.
* flat_refine: Neural-ODE refinement of a trained net with one of three cheap robustness terms:
    "noise": closed-loop weight-noise injection (gradient at the noisy weights, step on the clean ones)
    "asam":  adaptive SAM (elementwise |w|-scaled ascent of radius rho, then the gradient there)
    "cons":  open-loop noise-consistency penalty  lam * E|f_W(x) - f_{W(1+sigma z)}(x)|^2  on
             training states, added to the closed-loop final-state loss
"""
import copy, math, time
import numpy as np
import torch
import torch.nn.functional as F

from . import dynamics as D
from .refine import final_state_loss


def _rhs(x, u):
    r, v = x[:, :3], x[:, 3:]
    rn = r.norm(dim=1, keepdim=True)
    O = D.OMEGA
    a = -r / rn ** 3 + torch.stack([2 * O * v[:, 1] + O ** 2 * r[:, 0],
                                    -2 * O * v[:, 0] + O ** 2 * r[:, 1],
                                    torch.zeros_like(r[:, 2])], 1)
    return torch.cat([v, a + D.GAMMA * u], 1)


def fly_tv(policy, x0, T, dt=0.01, control_dt=0.05):
    """ZOH flight, policy(x, tgo) -> (B,3) thrust vector (|u| <= 1). Keeps autograd."""
    x = x0.clone()
    t = torch.zeros_like(T)
    u = policy(x, T - t)
    next_ctrl = torch.zeros_like(t) + control_dt
    for _ in range(int(math.ceil(T.max().item() / dt))):
        h = torch.clamp(T - t, min=0.0, max=dt)
        if not torch.any(h > 0):
            break
        hb = h[:, None]
        k1 = _rhs(x, u); k2 = _rhs(x + 0.5 * hb * k1, u)
        k3 = _rhs(x + 0.5 * hb * k2, u); k4 = _rhs(x + hb * k3, u)
        x = x + hb / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h
        due = t >= next_ctrl - 1e-12
        if torch.any(due):
            u = torch.where(due[:, None], policy(x, T - t), u)
            next_ctrl = torch.where(due, next_ctrl + control_dt, next_ctrl)
    tgt = torch.as_tensor(D.X_TARGET, dtype=x.dtype, device=x.device)
    return dict(x_final=x, pos_err_km=(x[:, :3] - tgt[:3]).norm(dim=1) * D.AU / 1e3,
                vel_err_ms=(x[:, 3:] - tgt[3:]).norm(dim=1) * D.VU)


def is_margin(net):
    return getattr(net, "saturating", False)


def head(net, out):
    if is_margin(net):
        return net.head(out)
    return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def inp(net, x, tgo):
    return x          # all pilot nets are autonomous (6 inputs); tgo kept for generality


def plain_policy(net):
    return lambda x, tgo: net(inp(net, x, tgo))


def raw_policy(module, net):
    """module: anything with .raw(x) (e.g. MTJGCNet built from net); net decides the head/inputs."""
    return lambda x, tgo: head(net, module.raw(inp(net, x, tgo)))


class NoisyPolicy:
    """Per-flight multiplicative weight noise (see module doc). Differentiable w.r.t. net weights."""

    def __init__(self, net, B, sigma, gen, weights=None, kind="mult", bits=8):
        """kind "mult": W(1 + sigma z). kind "lsb": W + sigma * LSB_col * z, with LSB_col the
        per-column 8-bit step max|W_col|/127 (the scale of quantisation and device-spread errors on
        the chip). weights: optional replacement weights (e.g. STE fake-quantised ones)."""
        self.net = net
        lins = net.linear_layers()
        Ws = weights if weights is not None else [l.weight for l in lins]
        qmax = 2 ** (bits - 1) - 1
        self.W = []
        for W in Ws:
            z = torch.randn((B,) + W.shape, generator=gen) if sigma > 0 else None
            if z is None:
                self.W.append(W.unsqueeze(0).expand((B,) + W.shape))
            elif kind == "mult":
                self.W.append(W.unsqueeze(0) * (1.0 + sigma * z))
            else:
                lsb = W.detach().abs().amax(1, keepdim=True) / qmax
                self.W.append(W.unsqueeze(0) + sigma * lsb.unsqueeze(0) * z)
        self.b = [l.bias for l in lins]

    def __call__(self, x, tgo):
        h = (inp(self.net, x, tgo) - self.net.x_mean) / self.net.x_std
        n = len(self.W)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.bmm(W, h.unsqueeze(2)).squeeze(2) + b
            if i < n - 1:
                h = F.softplus(h)
        return head(self.net, h)


def fake_quant(net, bits):
    """Per-output-column signed symmetric weight quantisation (same rule as mtj.py/hw_refine.py)."""
    q = copy.deepcopy(net)
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for l in q.linear_layers():
            s = l.weight.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
            l.weight.copy_(torch.clamp(torch.round(l.weight / s), -qmax, qmax) * s)
    return q


def ste_quant(net, bits=8):
    """Per-column fake-quantised weights with a straight-through gradient to the float weights."""
    qmax = 2 ** (bits - 1) - 1
    out = []
    for l in net.linear_layers():
        W = l.weight
        s = W.detach().abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
        Wq = torch.clamp(torch.round(W.detach() / s), -qmax, qmax) * s
        out.append(W + (Wq - W).detach())
    return out


def stats(res, tol_km=710e3, tol_frozen_km=300e3):
    p = res["pos_err_km"].detach().cpu()
    v = res["vel_err_ms"].detach().cpu()
    ok = torch.isfinite(p)
    pf = torch.where(ok, p, torch.full_like(p, float("inf")))
    return {"n": int(p.numel()), "median_km": float(pf.median()),
            "mean_km": float(p[ok].mean()) if ok.any() else float("nan"),
            "p95_km": float(pf.quantile(0.95)) if ok.all() else float("inf"),
            "pct_under_710k": 100.0 * float((pf < tol_km).float().mean()),
            "pct_arrived": 100.0 * float((pf < tol_frozen_km).float().mean()),   # frozen 13 Dec: < 300k km
            "vel_median_ms": float(v[ok].median()) if ok.any() else float("nan")}


# ---------------------------------------------------------------------------------------------
def flat_refine(net, X, T, method, iters, batch, lr, sigma=1e-3, sigma_ramp=0.3, rho=1e-3,
                lam=1.0, cons_states=None, dt=0.05, control_dt=0.05, X_val=None, T_val=None,
                val_every=20, val_sigma=None, seed=0, log=print, kind="lsb", val_q8=False,
                throttle_lr=0.0):
    """Adam refinement on the final-state loss plus one robustness term (see module doc).
    Validation = median miss over X_val flown on per-flight noise at val_sigma (default sigma),
    keeps the best by that number (robust objective). Returns (net, history)."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = copy.deepcopy(net).float().train()
    params = list(net.parameters())
    wparams = [l.weight for l in net.linear_layers()]
    opt = torch.optim.Adam(params, lr=lr)
    last = net.linear_layers()[-1]
    use_t = throttle_lr > 0 and is_margin(net)
    opt_t = torch.optim.Adam([last.weight, last.bias], lr=throttle_lr) if use_t else None
    val_sigma = sigma if val_sigma is None else val_sigma

    def validate():
        with torch.no_grad():
            g = torch.Generator().manual_seed(12345)
            Wv = ste_quant(net) if val_q8 else None
            s_noisy = stats(fly_tv(NoisyPolicy(net, len(X_val), val_sigma, g, weights=Wv, kind=kind),
                                   X_val, T_val, dt, control_dt))
            s_clean = stats(fly_tv(plain_policy(net), X_val, T_val, dt, control_dt))
        return s_clean, s_noisy

    c0, n0 = validate()
    log(f"[{method}] start: clean median {c0['median_km']:.4g} km | noisy(sigma {val_sigma:g}) "
        f"median {n0['median_km']:.4g} km, {n0['pct_under_710k']:.0f}% < 710k")
    best = n0["median_km"]; best_state = copy.deepcopy(net.state_dict())
    hist = [(0, float("nan"), c0["median_km"], n0["median_km"], n0["pct_under_710k"], 0.0)]
    t0 = time.time()
    for it in range(1, iters + 1):
        s_now = sigma * min(1.0, it / max(1, sigma_ramp * iters))
        j = torch.as_tensor(rng.choice(len(T), size=batch, replace=False))
        xb, tb = X[j], T[j]
        if method == "noise":
            loss = final_state_loss(fly_tv(NoisyPolicy(net, batch, s_now, gen, kind=kind), xb, tb, dt, control_dt)["x_final"])
            opt.zero_grad(set_to_none=True); loss.backward()
        elif method == "q8":
            # weights-only chip-aware step (8-bit per-column STE), optional LSB noise for spread
            pol = NoisyPolicy(net, batch, s_now, gen, weights=ste_quant(net), kind="lsb")
            loss = final_state_loss(fly_tv(pol, xb, tb, dt, control_dt)["x_final"])
            opt.zero_grad(set_to_none=True); loss.backward()
        elif method == "asam":
            loss = final_state_loss(fly_tv(plain_policy(net), xb, tb, dt, control_dt)["x_final"])
            opt.zero_grad(set_to_none=True); loss.backward()
            with torch.no_grad():
                tw = [w.abs() * w.grad for w in wparams]
                nrm = torch.sqrt(sum((t ** 2).sum() for t in tw)).clamp_min(1e-30)
                eps = [rho * w.abs() * t / nrm for w, t in zip(wparams, tw)]
                for w, e in zip(wparams, eps):
                    w.add_(e)
            loss = final_state_loss(fly_tv(plain_policy(net), xb, tb, dt, control_dt)["x_final"])
            opt.zero_grad(set_to_none=True); loss.backward()
            with torch.no_grad():
                for w, e in zip(wparams, eps):
                    w.sub_(e)
        elif method == "cons":
            loss = final_state_loss(fly_tv(plain_policy(net), xb, tb, dt, control_dt)["x_final"])
            k = torch.as_tensor(rng.choice(len(cons_states), size=2048, replace=False))
            xs = cons_states[k]
            tg = torch.zeros(len(xs))
            xx = xs[:, :6]
            clean = plain_policy(net)(xx, tg)
            noisy = NoisyPolicy(net, len(xx), s_now, gen, kind=kind)(xx, tg)
            pen = ((noisy - clean) ** 2).sum(1).mean()
            loss_tot = loss + lam * pen
            opt.zero_grad(set_to_none=True); loss_tot.backward()
        else:
            raise ValueError(method)
        if not torch.isfinite(loss):
            log(f"iter {it}: non-finite loss, skipped"); opt.zero_grad(set_to_none=True); continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if use_t:
            # throttle row (output 4) gets its own, larger Adam step; the main optimiser never moves it
            gw, gb = last.weight.grad[3].clone(), last.bias.grad[3].clone()
            last.weight.grad[3].zero_(); last.bias.grad[3].zero_()
            opt.step()
            last.weight.grad.zero_(); last.bias.grad.zero_()
            last.weight.grad[3].copy_(gw); last.bias.grad[3].copy_(gb)
            opt_t.step()
        else:
            opt.step()
        if it % val_every == 0 or it == iters:
            c, n = validate()
            hist.append((it, loss.item(), c["median_km"], n["median_km"], n["pct_under_710k"], time.time() - t0))
            log(f"[{method}] iter {it:4d} sigma {s_now:.1e} loss {loss.item():.3e} | clean median "
                f"{c['median_km']:.4g} km | noisy median {n['median_km']:.4g} km, "
                f"{n['pct_under_710k']:.0f}% < 710k | {time.time()-t0:.0f}s")
            if n["median_km"] < best:
                best, best_state = n["median_km"], copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.eval()
    return net, np.array(hist)
