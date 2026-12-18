"""Stage 3: gradient-free fine-tuning of a refined G&CNET on the closed-loop miss.

Two methods, both scored on the closed loop (no open-loop proxy), as locked in the
study plan (RQ5 / section 3.5):

  * cma-es  - CMA-ES over a digital-parameter subset (default: all biases + the
              output-layer weights, ~771 of 34,307). Cheap, low-dimensional.
  * es      - antithetic Gaussian evolution strategy over all 34,307 weights, with
              a rank-shaped update pushed through Adam on the mean.

The population is flown as one batch: the network's parameters are lifted to a
(P, D) tensor and every layer becomes a batched matmul (torch.bmm). This must match
GCNet.forward to float precision; verify_batched() checks that.

Nothing here touches the MTJ model yet: with sigma0 small and only a handful of
parameters perturbed, the miss moves by a few percent, which is what we want.
"""
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import dynamics as D
from .closed_loop import fly, summarise

_HERE = os.path.dirname(__file__)


# ----------------------------------------------------------------------------- params
def param_spec(model):
    """[(name, shape), ...] in the exact order parameters_to_vector flattens them."""
    return [(n, tuple(p.shape)) for n, p in model.named_parameters()]


def flat_params(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()


def vector_to_model(vec, template):
    m = copy.deepcopy(template)
    torch.nn.utils.vector_to_parameters(vec.detach().cpu().float(), m.parameters())
    return m


def _offsets(spec):
    out, o = [], 0
    for n, shape in spec:
        k = int(np.prod(shape))
        out.append((n, shape, o, k))
        o += k
    return out, o


def selection_indices(spec, target):
    """Indices into the flat vector for cma-es. target: 'biases+output' or 'all'."""
    offs, _ = _offsets(spec)
    sel = []
    for n, shape, o, k in offs:
        if target == "all" or n.endswith(".bias") or n == "net.6.weight":
            sel += list(range(o, o + k))
    return np.array(sel, dtype=np.int64)


# ----------------------------------------------------------------------------- batched net
def make_batched_policy(theta, x_mean, x_std, spec):
    """theta: (P, D). Returns policy(x: (P*F, 6)) -> (P*F, 3), bit-equal to GCNet."""
    P = theta.shape[0]
    offs, _ = _offsets(spec)
    d = {n: theta[:, o:o + k].reshape((P,) + shape) for n, shape, o, k in offs}
    (W0, b0, W1, b1, W2, b2, W3, b3) = (d[n] for n, _ in spec)
    xm = x_mean.view(1, 1, -1)
    xs = x_std.view(1, 1, -1)

    def policy(x):
        Fl = x.shape[0] // P
        z = (x.view(P, Fl, -1) - xm) / xs
        h = F.softplus(torch.bmm(z, W0.transpose(1, 2)) + b0.unsqueeze(1))
        h = F.softplus(torch.bmm(h, W1.transpose(1, 2)) + b1.unsqueeze(1))
        h = F.softplus(torch.bmm(h, W2.transpose(1, 2)) + b2.unsqueeze(1))
        o = torch.bmm(h, W3.transpose(1, 2)) + b3.unsqueeze(1)
        o = o / o.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return o.reshape(-1, 3)

    return policy


def verify_batched(model, device):
    """Max |batched - GCNet| over random inputs; must be ~1e-6 (float32)."""
    spec = param_spec(model)
    theta = flat_params(model).view(1, -1).to(device)
    pol = make_batched_policy(theta, model.x_mean.to(device), model.x_std.to(device), spec)
    x = (torch.rand(11, 6, device=device) - 0.5) * 2.0
    with torch.no_grad():
        a = pol(x).cpu()
        b = model.cpu()(x.cpu())
    return (a - b).abs().max().item()


# ----------------------------------------------------------------------------- fitness
def _fitness(theta, Xf, Tf, spec, model, cfg, control_dt):
    """theta (P,D) -> per-candidate mean squared final-state loss (P,), in AU/VU units."""
    P, Fl = theta.shape[0], Xf.shape[0]
    X = Xf.unsqueeze(0).expand(P, Fl, -1).reshape(P * Fl, -1)
    T = Tf.unsqueeze(0).expand(P, Fl).reshape(-1)
    pol = make_batched_policy(theta, model.x_mean.to(theta.device),
                              model.x_std.to(theta.device), spec)
    res = fly(pol, X, T, dt=cfg.dt, mode=cfg.mode, control_dt=control_dt)
    xf = res["x_final"].view(P, Fl, 6)
    tgt = torch.as_tensor(D.X_TARGET, dtype=xf.dtype, device=xf.device)
    e = xf - tgt
    loss = (cfg.w_pos * (e[..., :3] ** 2).sum(-1) + cfg.w_vel * (e[..., 3:] ** 2).sum(-1))
    return loss.mean(1)


def _validate(theta_vec, Xv, Tv, spec, model, cfg, control_dt):
    th = theta_vec.view(1, -1)
    res = fly(make_batched_policy(th, model.x_mean.to(th.device),
                                  model.x_std.to(th.device), spec),
              Xv, Tv, dt=cfg.dt, mode=cfg.mode, control_dt=control_dt)
    return summarise(res)


# ----------------------------------------------------------------------------- data
def load_pool(run_dir, cfg, log=print):
    """Return (Xtr, Ttr, Xval, Tval) from runs/<run>/data_train.npz, split like refine.py."""
    tr = np.load(os.path.join(run_dir, "data_train.npz"))
    x0, T, lamf = tr["x_start"], tr["T64"], tr["lam_f"]
    if cfg.pool == "narrow":
        nom = np.array(json.load(open(os.path.join(_HERE, "nominal_solution.json")))["lam_f"])
        nom = nom / np.linalg.norm(nom)
        lf = lamf / np.linalg.norm(lamf, axis=1, keepdims=True)
        keep = (np.abs(lf - nom).max(1) / np.abs(nom).max()) < 2e-3
        x0, T = x0[keep], T[keep]
    log(f"pool {cfg.pool}: {len(T)} start states")
    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(T))
    vi, ti = idx[:cfg.n_val], idx[cfg.n_val:]
    return x0[ti], T[ti], x0[vi], T[vi], rng


# ----------------------------------------------------------------------------- calibration
def calibrate(model, X, T, cfg, flight, device, sigmas, n=128, draws=4, log=print):
    """Per-parameter sigma sweep: report the %% change in closed-loop loss vs sigma.

    Pick the sigma0 where the loss moves by roughly 1-10 % (small enough to stay in
    the linear regime, large enough to give the optimiser signal).
    """
    spec = param_spec(model)
    model = model.to(device)
    base = flat_params(model).to(device)
    rng = np.random.default_rng(cfg.seed + 1)
    j = rng.choice(len(T), size=n, replace=False)
    Xf = torch.as_tensor(X[j], device=device, dtype=torch.float32)
    Tf = torch.as_tensor(T[j], device=device, dtype=torch.float32)
    with torch.no_grad():
        l0 = _fitness(base.view(1, -1), Xf, Tf, spec, model, cfg, flight.control_dt).item()
    log(f"calibration baseline loss {l0:.4g} (n={n}, {draws} draws/sigma); tol ~1-10%")
    rows = []
    g = torch.Generator(device="cpu").manual_seed(cfg.seed + 2)
    for s in sigmas:
        vals = []
        for _ in range(draws):
            eps = torch.randn(base.numel(), generator=g).to(device)
            th = (base + s * eps).view(1, -1)
            with torch.no_grad():
                vals.append(_fitness(th, Xf, Tf, spec, model, cfg, flight.control_dt).item())
        pct = 100.0 * (float(np.mean(vals)) - l0) / l0
        rows.append((s, float(np.mean(vals)), pct))
        log(f"  sigma {s:.1e}: loss {np.mean(vals):.4g}  ({pct:+.2f} %)")
    return l0, rows


# ----------------------------------------------------------------------------- optimisers
def _evolve_cma(model, Xtr, Ttr, Xv, Tv, cfg, flight, device, rng, log, live=None):
    import cma
    spec = param_spec(model)
    base = flat_params(model)
    base_np = base.cpu().numpy().astype(np.float64)
    sel = selection_indices(spec, cfg.target)
    log(f"cma-es over {len(sel)} params (target '{cfg.target}'), popsize {cfg.popsize}")
    es = cma.CMAEvolutionStrategy(base_np[sel], cfg.sigma0,
                                  {"popsize": cfg.popsize, "seed": cfg.seed, "verbose": -9})
    Xv_t = torch.as_tensor(Xv, device=device, dtype=torch.float32)
    Tv_t = torch.as_tensor(Tv, device=device, dtype=torch.float32)
    base_t = base.to(device)

    def full_from(xsel):
        v = base_np.copy()
        v[sel] = xsel
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    s0 = _validate(base_t, Xv_t, Tv_t, spec, model, cfg, flight.control_dt)
    best_val, best_theta = s0["pos_err_km_mean"], base.clone()
    hist = [(0, float("nan"), s0["pos_err_km_mean"], s0["pos_err_km_median"],
             s0["vel_err_ms_mean"], 0.0)]
    log(f"gen 0: val mean {s0['pos_err_km_mean']:.4g} km, median {s0['pos_err_km_median']:.4g} km")
    t0 = time.time()
    gen = 0
    while gen < cfg.generations:
        gen += 1
        sols = es.ask()
        P = len(sols)
        Theta = base_t.unsqueeze(0).repeat(P, 1).contiguous()
        for i, s in enumerate(sols):
            Theta[i, torch.as_tensor(sel, device=device)] = torch.as_tensor(
                s, dtype=torch.float32, device=device)
        j = rng.choice(len(Ttr), size=cfg.n_fitness_flights, replace=False)
        Xf = torch.as_tensor(Xtr[j], device=device, dtype=torch.float32)
        Tf = torch.as_tensor(Ttr[j], device=device, dtype=torch.float32)
        with torch.no_grad():
            fits = _fitness(Theta, Xf, Tf, spec, model, cfg, flight.control_dt).cpu().numpy()
        es.tell(sols, fits.tolist())
        if live is not None:   # current CMA mean, so the viewer shows the search moving
            live(gen, lambda: vector_to_model(full_from(np.asarray(es.mean)).cpu(), model),
                 {"fitness_min": float(fits.min()), "fitness_mean": float(fits.mean())})
        if gen % cfg.val_every == 0 or gen == cfg.generations:
            for tag, xsel in (("mean", es.mean), ("best", es.result.xbest)):
                th = full_from(np.asarray(xsel))
                s = _validate(th, Xv_t, Tv_t, spec, model, cfg, flight.control_dt)
                if s["pos_err_km_mean"] < best_val:
                    best_val, best_theta = s["pos_err_km_mean"], th.cpu().clone()
                log(f"gen {gen} [{tag}] fit_min {fits.min():.4g} | val mean "
                    f"{s['pos_err_km_mean']:.4g} median {s['pos_err_km_median']:.4g} "
                    f"km vel {s['vel_err_ms_mean']:.3g} m/s | {time.time()-t0:.0f}s")
            hist.append((gen, float(fits.min()), best_val, np.nan, np.nan, time.time() - t0))
        elif gen % 5 == 0:
            log(f"gen {gen}: fit_min {fits.min():.4g} (best val so far {best_val:.4g} km) "
                f"{time.time()-t0:.0f}s")
    return best_theta, hist, {"param_subset": int(len(sel))}


def _evolve_es(model, Xtr, Ttr, Xv, Tv, cfg, flight, device, rng, log, live=None):
    torch.manual_seed(cfg.seed + 7)
    spec = param_spec(model)
    Dtot = flat_params(model).numel()
    theta = torch.nn.Parameter(flat_params(model).to(device))
    opt = torch.optim.Adam([theta], lr=cfg.es_lr)
    halves = max(1, cfg.popsize // 2)
    Xv_t = torch.as_tensor(Xv, device=device, dtype=torch.float32)
    Tv_t = torch.as_tensor(Tv, device=device, dtype=torch.float32)

    s0 = _validate(theta.detach(), Xv_t, Tv_t, spec, model, cfg, flight.control_dt)
    best_val, best_theta = s0["pos_err_km_mean"], theta.detach().cpu().clone()
    hist = [(0, float("nan"), s0["pos_err_km_mean"], s0["pos_err_km_median"],
             s0["vel_err_ms_mean"], 0.0)]
    log(f"es over {Dtot} params, popsize {2*halves}, Adam lr {cfg.es_lr:g}")
    log(f"gen 0: val mean {s0['pos_err_km_mean']:.4g} km, median {s0['pos_err_km_median']:.4g} km")
    t0 = time.time()
    signs = torch.cat([torch.ones(halves), -torch.ones(halves)]).to(device)
    for gen in range(1, cfg.generations + 1):
        eps = torch.randn(halves, Dtot, device=device)
        cand = theta.detach()
        Theta = torch.cat([cand + cfg.sigma0 * eps, cand - cfg.sigma0 * eps], 0)
        j = rng.choice(len(Ttr), size=cfg.n_fitness_flights, replace=False)
        Xf = torch.as_tensor(Xtr[j], device=device, dtype=torch.float32)
        Tf = torch.as_tensor(Ttr[j], device=device, dtype=torch.float32)
        with torch.no_grad():
            fits = _fitness(Theta, Xf, Tf, spec, model, cfg, flight.control_dt).cpu().numpy()
        order = np.argsort(fits)
        ranks = np.empty(len(fits))
        ranks[order] = np.arange(len(fits))
        u = (len(fits) - 1) / 2.0 - ranks          # best (lowest loss) -> largest +
        u_t = torch.as_tensor(u, dtype=torch.float32, device=device)
        eps_all = torch.cat([eps, -eps], 0)        # (Theta_i - theta) / sigma0
        g = (u_t[:, None] * eps_all).sum(0) / len(fits)   # direction toward good candidates
        opt.zero_grad(set_to_none=True)
        theta.grad = -g          # Adam descends; we want +g (ascent on reward = -loss)
        opt.step()
        if live is not None:
            live(gen, lambda: vector_to_model(theta.detach().cpu(), model),
                 {"fitness_min": float(fits.min()), "fitness_mean": float(fits.mean())})
        if gen % cfg.val_every == 0 or gen == cfg.generations:
            s = _validate(theta.detach(), Xv_t, Tv_t, spec, model, cfg, flight.control_dt)
            if s["pos_err_km_mean"] < best_val:
                best_val, best_theta = s["pos_err_km_mean"], theta.detach().cpu().clone()
            hist.append((gen, float(fits.min()), best_val, s["pos_err_km_median"],
                         s["vel_err_ms_mean"], time.time() - t0))
            log(f"gen {gen}: fit_min {fits.min():.4g} | val mean {s['pos_err_km_mean']:.4g} "
                f"median {s['pos_err_km_median']:.4g} km vel {s['vel_err_ms_mean']:.3g} m/s "
                f"| {time.time()-t0:.0f}s")
        elif gen % 5 == 0:
            log(f"gen {gen}: fit_min {fits.min():.4g} (best val {best_val:.4g} km) "
                f"{time.time()-t0:.0f}s")
    return best_theta, hist, {}


def evolve(model, Xtr, Ttr, Xv, Tv, cfg, flight, device, log=print, live=None):
    """Dispatch on cfg.method; returns (best_model, history ndarray, extra)."""
    rng = np.random.default_rng(cfg.seed + 3)
    diff = verify_batched(model, device)
    log(f"batched-policy vs GCNet max|diff| = {diff:.3e}")
    assert diff < 1e-5, "batched policy does not match GCNet"
    if cfg.method == "cma-es":
        best_theta, hist, extra = _evolve_cma(model, Xtr, Ttr, Xv, Tv, cfg, flight, device, rng, log, live)
    elif cfg.method == "es":
        best_theta, hist, extra = _evolve_es(model, Xtr, Ttr, Xv, Tv, cfg, flight, device, rng, log, live)
    else:
        raise ValueError(f"unknown method {cfg.method!r}")
    best_model = vector_to_model(best_theta, model)
    return best_model, np.array(hist, dtype=float), extra
