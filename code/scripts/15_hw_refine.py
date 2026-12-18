"""Step 15: chip-aware Neural-ODE refinement (gcnet/hw_refine.py).

Refines a net with a differentiable MTJ-chip stand-in in the loop (8-bit per-column weights with
STE, a fresh device-spread chip every step, DAC rounding), so it keeps working after deployment.

    python scripts/15_hw_refine.py --run big --iterations 300                 # GPU laptop
    python scripts/15_hw_refine.py --run big --device-sigma 0 --dac-bits none  # weights only
Then judge it on the full simulator (ADC, read noise, row groups too):
    python scripts/14_mtj_sweep.py --run big --model gcnet_hwref.pt --out hwref_check

Writes runs/<run>/<out> (plain GCNet checkpoint), <out stem>_history.csv, <out stem>_summary.json.
Does not read or change RefineConfig / refine.py settings (they belong to the float refinement).
"""
import argparse, os, json
import numpy as np
import torch
from _common import run_dir, save_json, Timer, CODE
from gcnet.model import GCNet
from gcnet.margin import MarginNet
from gcnet.live import LiveWriter
from gcnet.train import pick_device
from gcnet.hw_refine import hw_refine


def none_or_int(s):
    return None if s.lower() in ("none", "ideal") else int(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--init", default="gcnet_big_refined2.pt", help="checkpoint in runs/<run>/ or checkpoints/")
    ap.add_argument("--out", default="gcnet_hwref.pt")
    ap.add_argument("--margin", type=float, default=None,
                    help="fly the T x k time-margin task: load a MarginNet(g=this) instead of GCNet; "
                         "data comes from a margin run (--run big_m110, no lam_f, narrow pool = n_narrow)")
    # chip stand-in
    ap.add_argument("--weight-bits", type=int, default=8)
    ap.add_argument("--dac-bits", type=none_or_int, default=7)
    ap.add_argument("--dac-first", default="same", help="first-layer DAC bits: same | none | int")
    ap.add_argument("--tmr", type=float, default=1.5)
    ap.add_argument("--device-sigma", type=float, default=0.05)
    ap.add_argument("--standin", default="exact", choices=["exact", "fast"],
                    help="exact = full mtj.py simulator in the forward pass (ADC, read noise, groups); fast = weights/DAC/spread only")
    ap.add_argument("--adc-bits", type=none_or_int, default=9)
    ap.add_argument("--read-noise", type=float, default=0.01)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--adc-range", default="layer", choices=["layer", "slice", "column"])
    ap.add_argument("--n-reads", type=int, default=1)
    ap.add_argument("--digital", default="none", help="layers on an exact digital MAC, e.g. 3 or 0,3")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="AdamW decoupled weight decay (flatter, smaller weights)")
    ap.add_argument("--train-wer", type=float, default=0.0, help="symmetric bit-flip rate during training")
    ap.add_argument("--recal-every", type=int, default=20, help="re-calibrate DAC ranges every N steps (0 = never)")
    ap.add_argument("--cal-states", type=int, default=8000)
    # optimisation
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--batch-flights", type=int, default=256, help="use 64-128 on CPU")
    ap.add_argument("--lr", type=float, default=1e-5, help="Adam lr on the latent weights; STE needs more than the "
                    "float refinement's 3e-7 to move weights across rounding steps")
    ap.add_argument("--min-lr", type=float, default=1e-8)
    ap.add_argument("--patience", type=int, default=5, help="validations without gain before lr x0.3")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--control-dt", type=float, default=0.05)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--val-chips", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--live-every", type=int, default=0)
    ap.add_argument("--live-keep", action="store_true")
    a = ap.parse_args()
    if a.dac_first not in ("same",):
        a.dac_first = none_or_int(a.dac_first)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = run_dir(a.run)
    dev = torch.device(a.device) if a.device else pick_device()
    for p in (os.path.join(out, a.init), os.path.join(CODE, "checkpoints", a.init), a.init):
        if os.path.isfile(p):
            break
    else:
        raise FileNotFoundError(a.init)
    net = MarginNet(g=a.margin) if a.margin is not None else GCNet()
    net.load_state_dict(torch.load(p, map_location="cpu")["state_dict"]); net = net.to(dev)
    tr = np.load(os.path.join(out, "data_train.npz"))
    x0, T = tr["x_start"], tr["T64"]
    if "lam_f" in tr:
        # same "narrow" start-state pool as scripts/05_refine.py
        nom = np.array(json.load(open(os.path.join(CODE, "gcnet", "nominal_solution.json")))["lam_f"])
        nom = nom / np.linalg.norm(nom)
        lf = tr["lam_f"] / np.linalg.norm(tr["lam_f"], axis=1, keepdims=True)
        keep = np.abs(lf - nom).max(1) / np.abs(nom).max() < 2e-3
        x0, T = x0[keep], T[keep]
    else:
        # margin data stores no lam_f; the first n_narrow starts are the delta = 1e-3 bundle
        n_narrow = int(tr["n_narrow"]) if "n_narrow" in tr.files else len(T)
        x0, T = x0[:n_narrow], T[:n_narrow]
    S = tr["states"].reshape(-1, 6)
    g = np.random.default_rng(0)
    x_cal = torch.as_tensor(S[g.choice(len(S), min(a.cal_states, len(S)), replace=False)], device=dev).float()
    print(f"device={dev} init={p} pool={len(T)} args={vars(a)}")
    with Timer("chip-aware refinement") as t:
        net, hist = hw_refine(net, x0, T, x_cal, a, live=LiveWriter(out, "hwrefine", a.live_every, a.live_keep))
    net = net.float().cpu()
    torch.save({"state_dict": net.state_dict(), "hw_refine_args": vars(a), "init": a.init,
                "kind": type(net).__name__}, os.path.join(out, a.out))
    stem = os.path.splitext(a.out)[0]
    np.savetxt(os.path.join(out, stem + "_history.csv"), hist, delimiter=",", comments="",
               header="iter,train_loss,chip_val_pos_km_mean,chip_val_pos_km_median,chip_val_vel_ms_mean,lr,seconds")
    best = int(np.nanargmin(hist[:, 2]))
    save_json(os.path.join(out, stem + "_summary.json"), dict(
        seconds=t.s, device=str(dev), args=vars(a),
        before=dict(pos_km_mean=hist[0, 2], pos_km_median=hist[0, 3]),
        best=dict(iter=hist[best, 0], pos_km_mean=hist[best, 2], pos_km_median=hist[best, 3])))
    print(f"saved {a.out}; best chip val mean {hist[best, 2]:.4g} km (median {hist[best, 3]:.4g}) at iter "
          f"{int(hist[best, 0])}; before {hist[0, 2]:.4g} km")
