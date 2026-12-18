"""Noise-immunity pilot, route 3: chip-aware training with a FRESH spread draw for every flight of
every step, with a growing-sigma curriculum (gcnet/immunity.py spread_train, fast stand-in:
8-bit bit-sliced differential cells with log-normal spread; no DAC/ADC/read noise).

    python scripts/26_spread_train.py --init runs/cloud_margin/k1.10/thr_q8.pt --data cloud_margin/k1.10 \
        --sigmas 0.0025 0.005 0.01 0.02 --steps-per 40 --out runs/cloud_margin/k1.10/spread_cur.pt
Judge with scripts/25_immunity_eval.py.
"""
import argparse, json, os
import numpy as np
import torch
from _common import CODE, run_dir, save_json
from gcnet import immunity as I
from gcnet.model import GCNet
from gcnet.margin import MarginNet

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True); ap.add_argument("--data", default="cloud_margin/k1.10")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0025, 0.005, 0.01, 0.02])
    ap.add_argument("--steps-per", type=int, default=40); ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-6); ap.add_argument("--throttle-lr", type=float, default=1e-4)
    ap.add_argument("--val-sigma", type=float, default=None); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(os.path.join(CODE, a.init), map_location="cpu")
    net = MarginNet(g=float(ck["state_dict"]["g"])) if ck.get("kind") == "MarginNet" else GCNet()
    net.load_state_dict(ck["state_dict"])
    tr = np.load(os.path.join(run_dir(a.data), "data_train.npz"))
    n = int(tr["n_narrow"]) if "n_narrow" in tr else len(tr["T64"]) // 2
    X = torch.as_tensor(tr["x_start"][:n], dtype=torch.float32); T = torch.as_tensor(tr["T64"][:n], dtype=torch.float32)
    perm = np.random.default_rng(0).permutation(n); vi, ti = perm[:100], perm[100:]
    net2, hist = I.spread_train(net, X[ti], T[ti], X[vi], T[vi], a.sigmas, a.steps_per, lr=a.lr, batch=a.batch,
                                throttle_lr=a.throttle_lr, val_sigma=a.val_sigma)
    torch.save({"state_dict": net2.state_dict(), "kind": type(net2).__name__, "args": vars(a)}, os.path.join(CODE, a.out))
    save_json(os.path.join(CODE, os.path.splitext(a.out)[0] + "_summary.json"), dict(args=vars(a), history=hist))
