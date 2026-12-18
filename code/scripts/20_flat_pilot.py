"""Flat-net pilot: cheap robustness refinement of an existing net (gcnet/robust.py flat_refine).

    python scripts/20_flat_pilot.py --method noise --sigma 1.0 --out flat_noise.pt
    python scripts/20_flat_pilot.py --method asam --rho 1e-3 --out flat_asam.pt
    python scripts/20_flat_pilot.py --method cons --sigma 1.0 --out flat_cons.pt
    python scripts/20_flat_pilot.py --method q8 --sigma 0 --out q8.pt    # weights-only chip-aware comparator
Start states: runs/<run>/data_train.npz delta-1e-3 bundle (first half), 200 held out for validation.
Noise kind "lsb" = additive noise in units of the per-column 8-bit step (chip-like); "mult" = W(1+sigma z).
Writes runs/<run>/<out> (+ _history.csv, _summary.json).
"""
import argparse, json, os, time
import numpy as np
import torch
from _common import run_dir, save_json, CODE
from gcnet.model import GCNet
from gcnet.margin import MarginNet
from gcnet.robust import flat_refine

def load(path):
    ck = torch.load(path, map_location="cpu")
    m = MarginNet(g=float(ck["state_dict"]["g"])) if ck.get("kind") == "MarginNet" else GCNet()
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="cloud_t100")
    ap.add_argument("--init", default=os.path.join(CODE, "checkpoints", "gcnet_big_refined2.pt"))
    ap.add_argument("--method", required=True, choices=["noise", "asam", "cons", "q8"])
    ap.add_argument("--kind", default="lsb", choices=["lsb", "mult"])
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=1e-3)
    ap.add_argument("--lam", default="auto")
    ap.add_argument("--iterations", type=int, default=120)
    ap.add_argument("--batch-flights", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--val-sigma", type=float, default=None)
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--throttle-lr", type=float, default=0.0, help="margin nets: separate Adam lr for the throttle output row")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = run_dir(a.run)
    net = load(a.init)
    tr = np.load(os.path.join(out, "data_train.npz"))
    n = len(tr["T64"]) // 2
    X = torch.as_tensor(tr["x_start"][:n], dtype=torch.float32)
    T = torch.as_tensor(tr["T64"][:n], dtype=torch.float32)
    perm = np.random.default_rng(0).permutation(n)
    vi, ti = perm[:200], perm[200:]
    S = torch.as_tensor(tr["states"].reshape(-1, 6))
    lam = a.lam if a.method == "cons" else 0.0
    if a.method == "cons" and lam == "auto":
        from gcnet.robust import fly_tv, plain_policy, NoisyPolicy
        from gcnet.refine import final_state_loss
        with torch.no_grad():
            l0 = final_state_loss(fly_tv(plain_policy(net), X[ti[:64]], T[ti[:64]], 0.05, 0.05)["x_final"]).item()
            g = torch.Generator().manual_seed(1)
            xs = S[torch.randperm(len(S), generator=g)[:2048]]
            p0 = ((NoisyPolicy(net, len(xs), a.sigma, g, kind=a.kind)(xs, None) - net(xs)) ** 2).sum(1).mean().item()
        lam = l0 / p0
        print(f"auto lam = loss {l0:.3e} / penalty {p0:.3e} = {lam:.3e}")
    t0 = time.time()
    vs = a.val_sigma if a.val_sigma is not None else (a.sigma if a.method != "q8" else 0.0)
    net2, hist = flat_refine(net, X[ti], T[ti], a.method, a.iterations, a.batch_flights, a.lr,
                             sigma=a.sigma, rho=a.rho, lam=float(lam), cons_states=S,
                             X_val=X[vi], T_val=T[vi], val_every=a.val_every, kind=a.kind,
                             val_sigma=vs, val_q8=(a.method == "q8"), throttle_lr=a.throttle_lr)
    secs = time.time() - t0
    torch.save({"state_dict": net2.state_dict(), "kind": type(net2).__name__, "args": vars(a)}, os.path.join(out, a.out))
    stem = os.path.splitext(a.out)[0]
    np.savetxt(os.path.join(out, stem + "_history.csv"), hist, delimiter=",", comments="",
               header="iter,loss,val_clean_median_km,val_noisy_median_km,val_noisy_pct_under_710k,seconds")
    save_json(os.path.join(out, stem + "_summary.json"), dict(args=vars(a), lam=lam, seconds=secs,
              history=hist.tolist()))
    print(f"saved {a.out} in {secs:.0f}s")
