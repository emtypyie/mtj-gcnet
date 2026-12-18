"""Step 5: Neural-ODE refinement of the trained network through the closed-loop flight dynamics.

    python scripts/05_refine.py --run baseline                   # defaults from RefineConfig
    python scripts/05_refine.py --run baseline --iterations 50   # quick test
Reads  runs/<run>/gcnet_ideal.pt and data_train.npz (start states x_start, flight times T64).
Writes runs/<run>/gcnet_refined.pt, refine_history.csv, refine_summary.json.
Then fly it with:  python scripts/04_fly.py --run <run> --model gcnet_refined.pt --mode zoh
"""
import argparse, os, json, dataclasses
import numpy as np
import torch
from _common import run_dir, save_json, Timer, CODE
from gcnet.config import RefineConfig, FlightConfig
from gcnet.model import GCNet
from gcnet.live import LiveWriter
from gcnet.train import pick_device
from gcnet.refine import refine

if __name__ == "__main__":
    c = RefineConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--init", default="gcnet_ideal.pt", help="checkpoint to start from")
    ap.add_argument("--out", default="gcnet_refined.pt")
    for f in dataclasses.fields(c):
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            ap.add_argument(flag, action="store_true", default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default,
                            **({"choices": ["narrow", "all"]} if f.name == "pool" else
                              {"choices": ["linesearch", "adam"]} if f.name == "optimizer" else {}))
    ap.add_argument("--live-keep", action="store_true",
                    help="also keep every snapshot in live/snaps/ for a full-history time-lapse")
    ap.add_argument("--live-every", type=int, default=0,
                    help="write a live snapshot every N steps for scripts/13_live_view.py (0 = off)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = RefineConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(c)})
    out = run_dir(a.run)
    dev = torch.device(a.device) if a.device else pick_device()
    ck = torch.load(os.path.join(out, a.init), map_location=dev)
    model = GCNet(); model.load_state_dict(ck["state_dict"])
    tr = np.load(os.path.join(out, "data_train.npz"))
    x0, T = tr["x_start"], tr["T64"]
    if cfg.pool == "narrow":
        # keep trajectories whose final costate direction is within ~1e-3 of the nominal one
        nom = np.array(json.load(open(os.path.join(CODE, "gcnet", "nominal_solution.json")))["lam_f"])
        nom = nom / np.linalg.norm(nom)
        lf = tr["lam_f"] / np.linalg.norm(tr["lam_f"], axis=1, keepdims=True)
        keep = np.abs(lf - nom).max(1) / np.abs(nom).max() < 2e-3
        x0, T = x0[keep], T[keep]
    print(f"device={dev} pool={cfg.pool} ({len(T)} start states) cfg={dataclasses.asdict(cfg)}")
    with Timer("refinement") as t:
        model, hist = refine(model, x0, T, cfg, FlightConfig(), dev,
                             live=LiveWriter(out, "refine", a.live_every, a.live_keep))
    model = model.float()
    torch.save({"state_dict": model.state_dict(), "refine_config": dataclasses.asdict(cfg),
                "init": a.init}, os.path.join(out, a.out))
    np.savetxt(os.path.join(out, "refine_history.csv"), hist, delimiter=",", comments="",
               header="iter,train_loss,val_pos_km_mean,val_pos_km_median,val_vel_ms_mean,lr,seconds")
    best = int(np.nanargmin(hist[:, 2]))
    save_json(os.path.join(out, "refine_summary.json"), dict(
        seconds=t.s, device=str(dev), config=dataclasses.asdict(cfg),
        before=dict(pos_km_mean=hist[0, 2], pos_km_median=hist[0, 3], vel_ms_mean=hist[0, 4]),
        best=dict(iter=hist[best, 0], pos_km_mean=hist[best, 2], pos_km_median=hist[best, 3],
                  vel_ms_mean=hist[best, 4])))
    print(f"saved {a.out}; best val pos mean {hist[best, 2]:.4g} km at iter {int(hist[best, 0])}")
