"""Time-margin pilot, data: BGOE expert sets for the design-thrust margin arms (gcnet/margin.py).

    python scripts/18_margin_data.py --k 1.05 1.10 --n-train 6000 --n-eval 1000 --workers 4
    python scripts/18_margin_data.py --solve       # first: margin nominals by continuation in the thrust ratio g
--solve writes runs/cloud_margin/nominals.json (copy in docs/review/artifacts/2026-12-13-margin-nominals.json).
Output: runs/cloud_margin/k<k>/data_{train,eval}.npz
"""
import argparse, json, os
import numpy as np
from _common import run_dir, Timer, CODE, save_json
from gcnet import margin as M
from gcnet.config import DataConfig

if __name__ == "__main__":
    d = DataConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, nargs="+", default=[1.05, 1.10])
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--n-endgame", type=int, default=0, help="extra samples in the last 5%% of each train trajectory")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-run", default=None, help="run dir to write to (default runs/cloud_margin/k<k>)")
    ap.add_argument("--solve", action="store_true", help="solve the margin nominals (continuation in g), then exit")
    a = ap.parse_args()
    if a.solve:
        nom0 = json.load(open(os.path.join(CODE, "gcnet", "nominal_solution.json")))
        lam, T = np.array(nom0["lam_f"]), nom0["T"]
        hist = [(1.0, lam, T)]
        for g in np.arange(0.99, 0.87, -0.01):          # T(g) table, each solve warm-started from the last
            l2, T2, e = M.solve_nominal(g, hist[-1][1], hist[-1][2] * (hist[-1][0] / g) ** 0.7)
            print(f"g={g:.3f} T/T_opt={T2/T:.4f} residual {e:.1e}", flush=True)
            hist.append((g, l2, T2))
            if T2 / T > 1.12:
                break
        res = {}
        for k in a.k:                                    # secant on g to hit T = k * T_opt
            gs = np.array([h[0] for h in hist]); ks = np.array([h[2] / T for h in hist])
            g0 = float(np.interp(k, ks, gs)); i = int(np.argmin(abs(gs - g0)))
            for _ in range(4):
                l2, T2, e = M.solve_nominal(g0, hist[i][1], hist[i][2])
                kk = T2 / T
                if abs(kk - k) < 2e-4:
                    break
                g0 = g0 + (k - kk) / ((ks[i] - kk) / (gs[i] - g0))
            res[f"{k:g}"] = dict(g=g0, lam_f=l2.tolist(), T=float(T2), k=float(kk), residual=e)
            print(f"k={k}: g={g0:.5f}, T={T2:.4f} (k={kk:.5f}), residual {e:.1e}")
        save_json(os.path.join(run_dir("cloud_margin"), "nominals.json"), dict(T_opt=T, arms=res))
        raise SystemExit
    nom_path = os.path.join(run_dir("cloud_margin"), "nominals.json")
    if not os.path.isfile(nom_path):   # fall back to the committed copy (same numbers), so --solve is optional
        nom_path = os.path.join(CODE, "..", "docs", "review", "artifacts", "2026-12-13-margin-nominals.json")
    nom = json.load(open(nom_path))
    for k in a.k:
        arm = nom["arms"][f"{k:g}"]
        g, lam, T = arm["g"], np.array(arm["lam_f"]), arm["T"]
        out = run_dir(a.out_run) if a.out_run else run_dir(os.path.join("cloud_margin", f"k{k:.2f}"))
        parts = []
        for i, delta in enumerate(d.deltas_train):
            with Timer(f"k={k} train delta={delta}"):
                parts.append(M.generate(lam, T, g, a.n_train // 2, delta, d.c_max, d.n_samples,
                                        seed=a.seed * 10 + i, workers=a.workers,
                                        n_endgame=a.n_endgame))
        tr = {kk: np.concatenate([p[kk] for p in parts]) for kk in parts[0]}
        tr["n_narrow"] = np.int64(len(parts[0]["T64"]))
        np.savez_compressed(os.path.join(out, "data_train.npz"), g=g, **tr)
        with Timer(f"k={k} eval"):
            ev = M.generate(lam, T, g, a.n_eval, d.delta_eval, d.c_max, d.n_samples,
                            seed=a.seed * 10 + 9, workers=a.workers)
        np.savez_compressed(os.path.join(out, "data_eval.npz"), g=g, **ev)
        print(f"k={k}: g={g:.4f}, train {len(tr['T64'])}, eval {len(ev['T64'])} -> {out}")
