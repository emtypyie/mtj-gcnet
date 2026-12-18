"""Behavioural-cloning training of the ideal G&CNET (cosine loss)."""
import time
import numpy as np
import torch

from .model import GCNet, cosine_loss, count_parameters


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(states, dirs, cfg, device=None, log=print, live=None):
    """states: (N,6) float32, dirs: (N,3) float32 unit vectors. Returns model, history."""
    device = device or pick_device()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    N = states.shape[0]
    idx = rng.permutation(N)
    n_val = int(cfg.val_fraction * N)
    vi, ti = idx[:n_val], idx[n_val:]
    X = torch.as_tensor(states, device=device)
    Y = torch.as_tensor(dirs, device=device)
    Xt, Yt, Xv, Yv = X[ti], Y[ti], X[vi], Y[vi]

    model = GCNet(n_hidden=cfg.n_hidden, n_layers=cfg.n_layers).to(device)
    model.set_normalisation(Xt.mean(0), Xt.std(0))
    lr = cfg.lr * (cfg.batch_size / 256 if cfg.lr_scale_with_batch else 1.0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=cfg.plateau_factor, patience=cfg.plateau_patience)
    log(f"params={count_parameters(model)} train={len(ti)} val={len(vi)} device={device} lr={lr:.2e}")

    hist, best, best_state = [], float("inf"), None
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(ti), device=device)
        tot = 0.0
        for b in range(0, len(ti), cfg.batch_size):
            j = perm[b:b + cfg.batch_size]
            loss = cosine_loss(model(Xt[j]), Yt[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        model.eval()
        with torch.no_grad():
            vl = sum(cosine_loss(model(Xv[b:b + 65536]), Yv[b:b + 65536]).item() * len(Xv[b:b + 65536])
                     for b in range(0, len(vi), 65536)) / len(vi)
        sched.step(vl)
        hist.append((ep, tot / len(ti), vl, opt.param_groups[0]["lr"], time.time() - t0))
        if live is not None:
            live(ep, model, {"train_loss": tot / len(ti), "val_loss": vl})
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == cfg.epochs - 1:
            log(f"epoch {ep:4d} train {tot/len(ti):.3e} val {vl:.3e} lr {opt.param_groups[0]['lr']:.1e} t {time.time()-t0:.0f}s")
        if opt.param_groups[0]["lr"] < 1e-8:
            log("learning rate exhausted, stopping")
            break
    model.load_state_dict(best_state)
    return model, np.array(hist)
