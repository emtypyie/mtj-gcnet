"""Stage 2: Neural-ODE refinement of a behaviour-cloned G&CNET (Origer & Izzo 2404.16908, Eq. 17-20).

The network is flown in closed loop from expert start states to each flight's optimal time of
flight T, and the squared final-state error to the target is back-propagated through the whole
flight into the weights. We back-propagate through our own fixed-step RK4 (gcnet/closed_loop.py,
fly_diff) instead of heyoka's variational equations; the gradient is the same quantity up to
integration error. Approved by mema on 11 Dec 2026 (docs/gap-F-refinement-proposal.md).
"""
import copy
import time
import numpy as np
import torch

from . import dynamics as D
from .closed_loop import fly, fly_diff, summarise


def final_state_loss(x_final, w_pos=1.0, w_vel=1.0):
    """Eq. 17 of 2404.16908, in non-dimensional units (AU, VU), optionally weighted."""
    tgt = torch.as_tensor(D.X_TARGET, dtype=x_final.dtype, device=x_final.device)
    e = x_final - tgt
    return (w_pos * (e[:, :3] ** 2).sum(1) + w_vel * (e[:, 3:] ** 2).sum(1)).mean()


def refine(model, x0_pool, T_pool, cfg, flight, device, log=print, live=None):
    """model: trained GCNet. x0_pool (N,6), T_pool (N,) float64 numpy arrays of expert start states.

    Returns the best model (by validation mean final position error) and a history array with
    columns (iter, train_loss, val_pos_km_mean, val_pos_km_median, val_vel_ms_mean, lr, seconds).
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dtype = torch.float64 if cfg.float64 else torch.float32
    model = model.to(device=device, dtype=dtype)
    idx = rng.permutation(len(T_pool))
    vi, ti = idx[:cfg.n_val], idx[cfg.n_val:]
    if len(ti) == 0:                    # tiny pools (e.g. the single nominal trajectory)
        ti = idx
    X = torch.as_tensor(x0_pool, device=device, dtype=dtype)
    T = torch.as_tensor(T_pool, device=device, dtype=dtype)
    Xv, Tv = (X[vi], T[vi]) if len(vi) else (X, T)
    kw = dict(dt=cfg.dt, mode=cfg.mode, control_dt=flight.control_dt)

    def validate():
        model.eval()
        s = summarise(fly(model, Xv, Tv, **kw))
        model.train()
        return s

    params = [p for p in model.parameters()]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    alpha = cfg.ls_step0                # line-search step length (norm of the full parameter step)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=cfg.plateau_factor, patience=cfg.plateau_patience)
    s0 = validate()
    log(f"before refinement: val pos mean {s0['pos_err_km_mean']:.4g} km, "
        f"median {s0['pos_err_km_median']:.4g} km, vel mean {s0['vel_err_ms_mean']:.4g} m/s")
    best, best_state = s0["pos_err_km_mean"], copy.deepcopy(model.state_dict())
    hist = [(0, float("nan"), s0["pos_err_km_mean"], s0["pos_err_km_median"],
             s0["vel_err_ms_mean"], cfg.lr, 0.0)]
    t0 = time.time()
    model.train()
    for it in range(1, cfg.iterations + 1):
        j = torch.as_tensor(rng.choice(ti, size=cfg.batch_flights, replace=False), device=device)
        res = fly_diff(model, X[j], T[j], **kw)
        loss = final_state_loss(res["x_final"], cfg.w_pos, cfg.w_vel)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            log(f"iter {it}: non-finite loss, step skipped")
            continue
        loss.backward()
        if cfg.optimizer == "adam":
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
        else:
            # normalised gradient step with a backtracking line search on the same batch
            # (2404.16908 mentions line search as one option for Eq. 20)
            with torch.no_grad():
                g = [p.grad.clone() for p in params]
                gn = torch.sqrt(sum((x ** 2).sum() for x in g))
                base = [p.detach().clone() for p in params]
                def trial(a_try):
                    for p, b, x in zip(params, base, g):
                        p.copy_(b - a_try * x / gn)
                    return final_state_loss(fly(model, X[j], T[j], **kw)["x_final"],
                                            cfg.w_pos, cfg.w_vel).item()
                # early-break backtracking: try alpha; if it helps, try 2*alpha once;
                # otherwise halve up to 3 times. Usually 1-2 extra flights per step.
                best_l, best_a = loss.item(), 0.0
                lt = trial(alpha)
                if lt < best_l:
                    best_l, best_a = lt, alpha
                    lt2 = trial(2 * alpha)
                    if lt2 < best_l:
                        best_l, best_a = lt2, 2 * alpha
                else:
                    a_try = alpha
                    for _ in range(3):
                        a_try /= 2
                        lt = trial(a_try)
                        if lt < best_l:
                            best_l, best_a = lt, a_try
                            break
                for p, b, x in zip(params, base, g):
                    p.copy_(b - best_a * x / gn)
                alpha = max(best_a, alpha / 4) if best_a > 0 else alpha / 4
                opt.param_groups[0]["lr"] = alpha
        is_val = it % cfg.val_every == 0 or it == cfg.iterations
        if live is not None and not is_val:
            live(it, model, {"loss": loss.item()})
        if is_val:
            s = validate()
            if live is not None:
                live(it, model, {"loss": loss.item(), "val_pos_km_mean": s["pos_err_km_mean"],
                                 "val_pos_km_median": s["pos_err_km_median"],
                                 "val_vel_ms_mean": s["vel_err_ms_mean"]}, force=True)
            if cfg.optimizer == "adam":
                sched.step(s["pos_err_km_mean"])
            lr = opt.param_groups[0]["lr"]
            hist.append((it, loss.item(), s["pos_err_km_mean"], s["pos_err_km_median"],
                         s["vel_err_ms_mean"], lr, time.time() - t0))
            log(f"iter {it:5d} loss {loss.item():.3e} | val pos mean {s['pos_err_km_mean']:.4g} km "
                f"median {s['pos_err_km_median']:.4g} km | vel mean {s['vel_err_ms_mean']:.4g} m/s "
                f"| lr {lr:.1e} | {time.time()-t0:.0f}s")
            if s["pos_err_km_mean"] < best:
                best, best_state = s["pos_err_km_mean"], copy.deepcopy(model.state_dict())
            if lr < cfg.min_lr:
                log("learning rate exhausted, stopping")
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, np.array(hist)
