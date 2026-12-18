"""Chip-in-the-loop evolution (RQ5 pilot, cloud 13 Dec 2026; mema's idea).

Start from a per-chip calibrated chip (scripts/27_chip_finetune.py --save-chip) and tune only the
DIGITAL knobs of that exact programmed chip with CMA-ES. Gradient-free: fitness comes only from
closed-loop flights on the full simulator (incl. read noise), so it needs no cell measurements.

Knobs (all in the digital periphery, nothing is re-programmed):
  * every bias (128 + 128 + 128 + 4 = 388)
  * a per-column gain on every column's digital scale s_w (388)
  -> 776 parameters. bias delta = x * bias_scale (per-layer RMS pre-activation), gain = exp(x).

Fitness (minimised): mean over the fitness flights of log10(final position miss / 300k km),
clipped below at -1 (so flights well inside 300k don't dominate). Lower = more flights arriving.
Population members are flown in ONE batch (each row carries its member's knobs).

    python scripts/29_chip_evolve.py --chip runs/cloud_evolve/cal_chip1.pt --read-noise 0.0005 \
        --generations 80 --popsize 16 --sigma0 3e-3 --out runs/cloud_evolve/evo_chip1
    python scripts/29_chip_evolve.py --chip ... --calibrate      # fitness change vs sigma, pick sigma0
"""
import argparse, csv, dataclasses, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import cma
from _common import CODE, run_dir, save_json
from gcnet import robust as R
from gcnet.margin import MarginNet
from gcnet.model import GCNet


class PopPolicy:
    """Rows [m*B:(m+1)*B] use member m's biases and column gains."""

    def __init__(self, chip, net, biases, gains, B):
        self.chip, self.net, self.b, self.g, self.B = chip, net, biases, gains, B

    def __call__(self, x, tgo=None):
        h = (x - self.chip.x_mean) / self.chip.x_std
        n = len(self.chip.layers)
        for i, lay in enumerate(self.chip.layers):
            y = lay(h) - lay.bias                                    # acc * s_w (digital scale)
            y = y * self.g[i].repeat_interleave(self.B, 0) + self.b[i].repeat_interleave(self.B, 0)
            h = F.softplus(y) if i < n - 1 else y
        return R.head(self.net, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", required=True)
    ap.add_argument("--data", default="cloud_margin/k1.10")
    ap.add_argument("--read-noise", type=float, default=0.0005)
    ap.add_argument("--generations", type=int, default=80)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--sigma0", type=float, default=3e-3)
    ap.add_argument("--n-fit", type=int, default=64)
    ap.add_argument("--resample-every", type=int, default=10, help="new fitness starts every N generations")
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--eval-offset", type=int, default=100, help="held-out starts [offset, offset+n): fresh, "
                    "not used by the calibration report (which used [0, 100)) nor by fitness (training pool)")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--target", default="out", choices=["out", "all"],
                    help="out = output-layer biases + gains only (8 params: 3 direction + throttle, x2); all = 776")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(os.path.join(CODE, a.chip), map_location="cpu", weights_only=False)
    chip = ck["chip"]
    nck = torch.load(os.path.join(CODE, ck["net_path"]), map_location="cpu")
    net = MarginNet(g=float(nck["state_dict"]["g"])) if nck.get("kind") == "MarginNet" else GCNet()
    for lay in chip.layers:
        lay.cfg = dataclasses.replace(lay.cfg, read_noise=a.read_noise)
    tr = np.load(os.path.join(run_dir(a.data), "data_train.npz"))
    n = int(tr["n_narrow"]) if "n_narrow" in tr else len(tr["T64"]) // 2
    Xp = torch.as_tensor(tr["x_start"][:n], dtype=torch.float32); Tp = torch.as_tensor(tr["T64"][:n], dtype=torch.float32)
    ev = np.load(os.path.join(run_dir(a.data), "data_eval.npz"))
    sl = slice(a.eval_offset, a.eval_offset + a.n_eval)
    Xe = torch.as_tensor(ev["x_start"][sl], dtype=torch.float32); Te = torch.as_tensor(ev["T64"][sl], dtype=torch.float32)
    rng = np.random.default_rng(a.seed)

    # bias scale per layer = RMS pre-activation on training states (ideal float view of this chip)
    S = torch.as_tensor(tr["states"].reshape(-1, 6)[rng.choice(len(tr["states"].reshape(-1, 6)), 4000, replace=False)])
    with torch.no_grad():
        h = (S - chip.x_mean) / chip.x_std
        scales = []
        for i, lay in enumerate(chip.layers):
            y = lay(h); scales.append(float(y.pow(2).mean().sqrt()))
            h = F.softplus(y) if i < len(chip.layers) - 1 else y
    b0 = [lay.bias.clone() for lay in chip.layers]
    sizes = [len(b) for b in b0]
    Dfull = 2 * sum(sizes)
    if a.target == "all":
        idx = np.arange(Dfull)
    else:                                   # output-layer biases and output-layer gains
        ob = sum(sizes[:-1]); og = sum(sizes) + sum(sizes[:-1])
        idx = np.concatenate([np.arange(ob, ob + sizes[-1]), np.arange(og, og + sizes[-1])])
    D = len(idx)

    def unpack(Xpop):
        """Xpop (P, D) numpy -> per-layer biases (P, out) and gains (P, out)."""
        full = np.zeros((len(Xpop), Dfull)); full[:, idx] = Xpop
        Xt = torch.as_tensor(full, dtype=torch.float32)
        bs, gs, k = [], [], 0
        for i, s in enumerate(sizes):
            bs.append(b0[i].unsqueeze(0) + Xt[:, k:k + s] * scales[i]); k += s
        for i, s in enumerate(sizes):
            gs.append(torch.exp(Xt[:, k:k + s])); k += s
        return bs, gs

    @torch.no_grad()
    def fly_pop(Xpop, X, T):
        P = len(Xpop)
        bs, gs = unpack(Xpop)
        pol = PopPolicy(chip, net, bs, gs, len(X))
        res = R.fly_tv(pol, X.repeat(P, 1), T.repeat(P), 0.05 if X is not Xe else 0.01, 0.05)
        return res["pos_err_km"].view(P, len(X))

    def fitness(miss):
        m = torch.nan_to_num(miss, nan=1e10, posinf=1e10)
        return torch.log10(m / 3e5).clamp_min(-1.0).mean(1).numpy()

    @torch.no_grad()
    def judge(x, label):
        out = {}
        for rn in sorted({0.0, a.read_noise, 0.005}):
            for lay in chip.layers:
                lay.cfg = dataclasses.replace(lay.cfg, read_noise=rn)
            m = fly_pop(x[None], Xe, Te)[0]
            out[rn] = dict(median_km=float(m.median()), pct_arrived=100.0 * float((m < 3e5).float().mean()),
                           pct_under_710k=100.0 * float((m < 7.1e5).float().mean()))
            print(f"[{label}] held-out rn {rn}: median {out[rn]['median_km']:.4g} km, "
                  f"{out[rn]['pct_arrived']:.0f}% < 300k, {out[rn]['pct_under_710k']:.0f}% < 710k", flush=True)
        for lay in chip.layers:
            lay.cfg = dataclasses.replace(lay.cfg, read_noise=a.read_noise)
        return out

    j = rng.choice(n, a.n_fit, replace=False)
    if a.calibrate:
        x0 = np.zeros((1, D))
        f0 = fitness(fly_pop(x0, Xp[j], Tp[j]))[0]
        print(f"fitness at x0: {f0:.4f}")
        for s in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3):
            Xs = np.random.default_rng(1).normal(0, s, (4, D))
            f = fitness(fly_pop(Xs, Xp[j], Tp[j]))
            print(f"sigma {s:g}: fitness mean {f.mean():.4f} (min {f.min():.4f}, max {f.max():.4f}) vs {f0:.4f}", flush=True)
        return

    before = judge(np.zeros(D), "before")
    es = cma.CMAEvolutionStrategy(np.zeros(D), a.sigma0, {"popsize": a.popsize, "seed": a.seed + 1, "verbose": -9,
                                                          "CMA_diagonal": a.target == "all"})
    hist, t0 = [], time.time()
    best_x, best_f = np.zeros(D), None
    for gen in range(a.generations):
        if gen and gen % a.resample_every == 0:
            j = rng.choice(n, a.n_fit, replace=False)
            best_f = None                                   # new fitness set: re-score the incumbent
        Xs = np.array(es.ask())
        Xall = np.vstack([Xs, best_x[None]])
        f = fitness(fly_pop(Xall, Xp[j], Tp[j]))
        es.tell(list(Xs), list(f[:-1]))
        if best_f is None or f[-1] > best_f:              # incumbent's score on the current set
            best_f = f[-1]
        k = int(np.argmin(f[:-1]))
        if f[k] < best_f:
            best_x, best_f = Xs[k].copy(), f[k]
        hist.append((gen, float(f[:-1].mean()), float(f[:-1].min()), float(best_f), es.sigma, time.time() - t0))
        if gen % 5 == 0 or gen == a.generations - 1:
            print(f"gen {gen:3d} fitness mean {f[:-1].mean():.4f} min {f[:-1].min():.4f} best {best_f:.4f} "
                  f"sigma {es.sigma:.2e} | {time.time()-t0:.0f}s", flush=True)
    after = judge(best_x, "after")
    if a.out:
        np.save(os.path.join(CODE, a.out + "_x.npy"), best_x)
        save_json(os.path.join(CODE, a.out + "_summary.json"), dict(args=vars(a), D=D, before=before, after=after,
                  seconds=time.time() - t0, history=hist))


if __name__ == "__main__":
    main()
