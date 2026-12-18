"""Step 2: generate expert (optimal) trajectories with BGOE, in parallel on CPU cores.

    python scripts/02_generate_data.py --run baseline --n-train 20000 --n-eval 1000 --workers 8
Output: runs/<run>/data_train.npz, runs/<run>/data_eval.npz
"""
import argparse, json, os
import numpy as np
from _common import CODE, run_dir, save_json, Timer
from gcnet.bgoe import generate
from gcnet.config import DataConfig

if __name__ == "__main__":
    d = DataConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--n-train", type=int, default=d.n_train_traj)
    ap.add_argument("--n-eval", type=int, default=d.n_eval_traj)
    ap.add_argument("--n-endgame", type=int, default=d.n_endgame,
                    help="extra samples in the last 5%% of each training trajectory")
    ap.add_argument("--workers", type=int, default=None, help="default: all logical cores")
    ap.add_argument("--seed", type=int, default=d.seed)
    a = ap.parse_args()
    nom = json.load(open(os.path.join(CODE, "gcnet", "nominal_solution.json")))
    lam_f, T = np.array(nom["lam_f"]), nom["T"]
    out = run_dir(a.run)
    timings = {}
    parts = []
    per = a.n_train // len(d.deltas_train)
    for i, delta in enumerate(d.deltas_train):
        with Timer(f"train bundle delta={delta} ({per} traj)") as t:
            parts.append(generate(lam_f, T, per, delta, d.c_max, d.n_samples,
                                  seed=a.seed * 10 + i, workers=a.workers, n_endgame=a.n_endgame))
        timings[f"train_delta_{delta}"] = t.s
        print(f"  kept {len(parts[-1]['T'])}/{per}")
    train = {k: np.concatenate([p[k] for p in parts]) if np.ndim(parts[0][k]) else parts[0][k]
             for k in parts[0]}
    np.savez_compressed(os.path.join(out, "data_train.npz"), **train)
    with Timer(f"eval set delta={d.delta_eval} ({a.n_eval} traj)") as t:
        ev = generate(lam_f, T, a.n_eval, d.delta_eval, d.c_max, d.n_samples,
                      seed=a.seed * 10 + 9, workers=a.workers)
    timings["eval"] = t.s
    np.savez_compressed(os.path.join(out, "data_eval.npz"), **ev)
    save_json(os.path.join(out, "timing_data.json"), timings)
    print(f"train trajectories {len(train['T'])}, eval {len(ev['T'])} -> {out}")
