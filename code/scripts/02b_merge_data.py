"""Merge expert data generated in parts (e.g. on two machines) into one run.

Split recipe (two machines, same total as one 100k run):
    win-4050:  python scripts/02_generate_data.py --run big_a --n-train 50000 --seed 0 --workers 6
    jane:      python scripts/02_generate_data.py --run big_b --n-train 50000 --seed 1 --workers 3
    (copy big_b/data_train.npz to win-4050, see AGENTS.md "Two machines")
    win-4050:  python scripts/02b_merge_data.py --parts big_a big_b --out big

Different --seed values give different trajectories (no duplicates). The eval set is taken from
the --eval-from part (default: the first one). Use the --seed 0 part there: every --seed 0 run has
the same 1,000 held-out starts as runs/baseline, so results stay comparable. The script checks this.
"""
import argparse, os
import numpy as np
from _common import run_dir, save_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True, help="run names holding data_train.npz")
    ap.add_argument("--out", required=True, help="run name to write the merged data to")
    ap.add_argument("--eval-from", default=None, help="part whose data_eval.npz is kept (default: first part)")
    ap.add_argument("--reference", default="baseline", help="run whose eval set must match ('' = skip check)")
    a = ap.parse_args()

    parts = [np.load(os.path.join(run_dir(p), "data_train.npz")) for p in a.parts]
    keys = parts[0].files
    for p, name in zip(parts[1:], a.parts[1:]):
        if set(p.files) != set(keys):
            raise SystemExit(f"{name} has different fields: {sorted(p.files)} vs {sorted(keys)}")
        for k in keys:
            if parts[0][k].ndim and parts[0][k].shape[1:] != p[k].shape[1:]:
                raise SystemExit(f"field {k!r}: shape {p[k].shape} in {name} does not match "
                                 f"{parts[0][k].shape} (generated with different options?)")
    merged = {k: (np.concatenate([p[k] for p in parts]) if parts[0][k].ndim else parts[0][k]) for k in keys}
    # duplicate check: identical start states would mean the same seed was used twice
    xs = merged["x_start"]
    n_unique = len(np.unique(np.round(xs, 12), axis=0))
    if n_unique < len(xs):
        raise SystemExit(f"{len(xs) - n_unique} duplicate trajectories: did two parts use the same --seed?")

    out = run_dir(a.out)
    np.savez_compressed(os.path.join(out, "data_train.npz"), **merged)
    src = a.eval_from or a.parts[0]
    ev = dict(np.load(os.path.join(run_dir(src), "data_eval.npz")))
    if a.reference:
        ref_path = os.path.join(run_dir(a.reference), "data_eval.npz")
        if os.path.exists(ref_path):
            ref = np.load(ref_path)["x_start"]
            n = min(len(ref), len(ev["x_start"]))
            if not np.allclose(ref[:n], ev["x_start"][:n], atol=1e-12, rtol=0):
                raise SystemExit(f"eval set of {src} differs from {a.reference}: use the --seed 0 part "
                                 f"as --eval-from (or pass --reference '' on purpose)")
            print(f"eval set matches {a.reference} ({n} starts)")
    np.savez_compressed(os.path.join(out, "data_eval.npz"), **ev)
    counts = {name: int(len(p["T"])) for name, p in zip(a.parts, parts)}
    save_json(os.path.join(out, "merge_info.json"), dict(parts=counts, total=int(len(merged["T"])),
                                                         eval_from=src))
    print(f"merged {counts} -> {len(merged['T'])} trajectories in runs/{a.out}/ (eval from {src})")
