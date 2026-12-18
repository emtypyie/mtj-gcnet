"""Step 6: diagnose the closed-loop miss (AGENTS.md section 6 checklist).

Given a trained network and its eval data, this answers, for the flights:
  * open-loop loss per flight (cosine, on that flight's exact expert states);
  * closed-loop final position/velocity error;
  * closest approach to the target and when it happens;
  * whether the flown states leave the training data (nearest-neighbour distance
    in standardised state space, compared with the expert eval states);
  * the RQ1 scatter: open-loop loss vs closed-loop final error.

    python scripts/06_diagnose.py --run baseline --model gcnet_ideal.pt --mode zoh --n 500

Writes runs/<run>/diagnostics/: scatter.png, sample_trajectories.png,
closest_approach.png, nn_distance.png, diagnose_summary.json
"""
import argparse, json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from _common import run_dir, save_json, Timer
from gcnet.config import FlightConfig
from gcnet.model import GCNet
from gcnet.train import pick_device
from gcnet.closed_loop import fly, summarise
from gcnet.dynamics import AU

TARGET = np.array([1.3, 0.0, 0.0], dtype=np.float64)


def _load(run, model_name, dev, dtype):
    ck = torch.load(os.path.join(run_dir(run), model_name), map_location=dev)
    model = GCNet().to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval().to(dtype)
    return model


def main():
    f = FlightConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--model", default="gcnet_ideal.pt")
    ap.add_argument("--mode", default="zoh", choices=["continuous", "zoh", "both"])
    ap.add_argument("--n", type=int, default=f.n_flights)
    ap.add_argument("--dt", type=float, default=f.dt)
    ap.add_argument("--control-dt", type=float, default=f.control_dt)
    ap.add_argument("--device", default=None)
    ap.add_argument("--nn-train-sub", type=int, default=400_000, help="train points for KD-tree")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    run = run_dir(a.run)
    diag = os.path.join(run, "diagnostics")
    os.makedirs(diag, exist_ok=True)
    dev = torch.device(a.device) if a.device else pick_device()
    rng = np.random.default_rng(a.seed)

    model = _load(a.run, a.model, dev, torch.float32)
    ev = np.load(os.path.join(run, "data_eval.npz"))
    n = min(a.n, len(ev["T"]))
    x0 = torch.as_tensor(ev["x_start"][:n], device=dev, dtype=torch.float32)
    T = torch.as_tensor(ev["T64"][:n], device=dev, dtype=torch.float32)
    est = ev["states"][:n]          # (n, 100, 6) expert states, start->target
    edir = ev["dirs"][:n]           # (n, 100, 3) expert directions

    # ---- open-loop loss per flight on the exact expert states --------------
    Xe = torch.as_tensor(est.reshape(-1, 6), device=dev)
    Ye = torch.as_tensor(edir.reshape(-1, 3), device=dev)
    with torch.no_grad():
        pred = model(Xe)
        per_sample = 1.0 - (pred * Ye).sum(-1)
    open_loop = per_sample.reshape(n, -1).mean(1).cpu().numpy()

    modes = ["continuous", "zoh"] if a.mode == "both" else [a.mode]
    summary = dict(run=a.run, model=a.model, n=n, dt=a.dt, control_dt=a.control_dt,
                   open_loop_mean=float(open_loop.mean()),
                   open_loop_median=float(np.median(open_loop)), modes={})

    # ---- training-distribution reference for NN distances ------------------
    tr = np.load(os.path.join(run, "data_train.npz"))
    Xtr = tr["states"].reshape(-1, 6)
    if len(Xtr) > a.nn_train_sub:
        Xtr = Xtr[rng.choice(len(Xtr), a.nn_train_sub, replace=False)]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    tree = cKDTree(((Xtr - mu) / sd).astype(np.float64))

    def nn_dist(states):  # states (..., 6) numpy
        z = ((states.reshape(-1, 6) - mu) / sd).astype(np.float64)
        d, _ = tree.query(z, k=1, workers=-1)
        return d.reshape(states.shape[:-1])

    nn_expert = nn_dist(est)  # in-distribution reference

    for mode in modes:
        print(f"\n=== mode {mode} ===")
        with Timer(f"flights ({n}, {mode})") as tm:
            res = fly(model, x0, T, dt=a.dt, mode=mode, control_dt=a.control_dt,
                      record_every=1)
        s = summarise(res)
        s["seconds"] = tm.s
        traj = res["trajectory"].cpu().numpy()          # fly stacks on dim 1 -> (B, nrec, 6)
        if traj.shape[0] == n:
            traj = traj.transpose(1, 0, 2)              # -> (nrec, B, 6)
        nrec = traj.shape[0]
        times = np.arange(nrec) * a.dt                   # (nrec,)
        Tn = T.cpu().numpy()
        # position distance to target over time
        pos = traj[:, :, :3]
        dist_km = np.linalg.norm(pos - TARGET, axis=2) * AU / 1e3   # (nrec, n)
        active = times[:, None] <= Tn[None, :] + 1e-9
        dist_masked = np.where(active, dist_km, np.inf)
        closest_km = dist_masked.min(0)
        closest_t = times[dist_masked.argmin(0)]

        # flown states -> NN distance (subsample time to keep it light)
        step = max(1, nrec // 120)
        flown_states = traj[::step].reshape(-1, 6).astype(np.float64)
        nn_flown = nn_dist(flown_states)

        s.update(
            closest_km_median=float(np.median(closest_km)),
            closest_km_p95=float(np.quantile(closest_km, 0.95)),
            frac_near_target=(closest_km < 1e4).mean(),
            nn_expert_median=float(np.median(nn_expert)),
            nn_flown_median=float(np.median(nn_flown)),
            nn_flown_p95=float(np.quantile(nn_flown, 0.95)),
            nn_flown_over_expert=float(np.median(nn_flown) / np.median(nn_expert)),
        )
        # spearman correlation open-loop vs closed-loop (RQ1 core)
        try:
            from scipy.stats import spearmanr
            rho, p = spearmanr(open_loop, res["pos_err_km"].cpu().numpy())
            s["spearman_openloop_vs_closedloop"] = float(rho)
            s["spearman_p"] = float(p)
        except Exception as e:
            s["spearman_error"] = str(e)
        summary["modes"][mode] = s
        print(json.dumps(s, indent=2))

        # ---- plots -------------------------------------------------------
        pe = res["pos_err_km"].cpu().numpy()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.loglog(np.clip(open_loop, 1e-9, None), np.clip(pe, 1, None), ".", ms=3, alpha=0.5)
        ax.set_xlabel("open-loop loss (1 - cos, per flight)")
        ax.set_ylabel("closed-loop final position error (km)")
        ax.set_title(f"RQ1 diagnostic ({mode})  rho={s.get('spearman_openloop_vs_closedloop', float('nan')):.3f}")
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(diag, f"scatter_{mode}.png"), dpi=130); plt.close(fig)

        # pick a few representative flights by final error
        order = np.argsort(pe)
        picks = [order[0], order[len(order) // 2], order[-1]]
        fig, ax = plt.subplots(figsize=(6, 6))
        for i in picks:
            ax.plot(pos[:, i, 0], pos[:, i, 1], lw=1.2, label=f"flown #{i} ({pe[i]:.0f} km)")
            ax.plot(est[i, :, 0], est[i, :, 1], "k:", lw=1, alpha=0.7)
        ax.plot([TARGET[0]], [TARGET[1]], "r*", ms=14, label="target")
        ax.set_aspect("equal"); ax.set_xlabel("x (AU)"); ax.set_ylabel("y (AU)")
        ax.set_title(f"flown (solid) vs expert (dotted), {mode}")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(diag, f"sample_trajectories_{mode}.png"), dpi=130); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        for i in picks:
            m = times <= Tn[i]
            ax.semilogy(times[m], np.clip(dist_km[m, i], 1, None), lw=1.2,
                        label=f"#{i} closest {closest_km[i]:.0f} km")
        ax.set_xlabel("time (sim units)"); ax.set_ylabel("distance to target (km)")
        ax.set_title(f"closest approach ({mode})"); ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(diag, f"closest_approach_{mode}.png"), dpi=130); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        nne, nnf = np.asarray(nn_expert).ravel(), np.asarray(nn_flown).ravel()
        bins = np.linspace(0, np.quantile(np.concatenate([nne, nnf]), 0.99), 60)
        ax.hist(nne, bins=bins, alpha=0.6, label="expert eval states")
        ax.hist(nnf, bins=bins, alpha=0.6, label="flown states")
        ax.set_xlabel("NN distance to training set (standardised)")
        ax.set_ylabel("count"); ax.set_title(f"does it leave the bundle? ({mode})")
        ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(diag, f"nn_distance_{mode}.png"), dpi=130); plt.close(fig)

    save_json(os.path.join(diag, "diagnose_summary.json"), summary)
    print(f"\nwrote {diag}")


if __name__ == "__main__":
    main()
