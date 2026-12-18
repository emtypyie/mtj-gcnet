"""Step 11: stage-3 evolutionary fine-tuning of the refined G&CNET on the closed-loop miss.

    python scripts/11_evolve.py --run baseline --calibrate          # sigma sweep (do this first)
    python scripts/11_evolve.py --run baseline --method cma-es       # default subset, ~771 params
    python scripts/11_evolve.py --run baseline --method es           # all 34,307 params
Reads runs/<run>/data_train.npz and the refined checkpoint (gcnet_refined2.pt if present,
else gcnet_refined.pt). Writes runs/<run>/gcnet_evolved.pt, evolve_history.csv,
evolve_summary.json (and evolve_calibration.json for --calibrate).
Then fly it with:  python scripts/04_fly.py --run <run> --model gcnet_evolved.pt --mode zoh
"""
import argparse, os, json, dataclasses
import numpy as np
import torch
from _common import run_dir, save_json, Timer
from gcnet.config import EvolutionConfig, FlightConfig
from gcnet.model import GCNet
from gcnet.live import LiveWriter
from gcnet.train import pick_device
from gcnet.evolve import calibrate, evolve, load_pool

SIGMAS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]

if __name__ == "__main__":
    c = EvolutionConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--init", default=None,
                    help="checkpoint to start from (default: gcnet_refined2.pt, else gcnet_refined.pt)")
    ap.add_argument("--out", default="gcnet_evolved.pt")
    ap.add_argument("--calibrate", action="store_true", help="sigma sweep and exit")
    ap.add_argument("--calib-n", type=int, default=128)
    ap.add_argument("--calib-draws", type=int, default=4)
    for f in dataclasses.fields(c):
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            ap.add_argument(flag, action="store_true", default=f.default)
        else:
            extra = ({"choices": ["cma-es", "es"]} if f.name == "method" else
                     {"choices": ["biases+output", "all"]} if f.name == "target" else
                     {"choices": ["zoh", "continuous"]} if f.name == "mode" else
                     {"choices": ["narrow", "all"]} if f.name == "pool" else {})
            ap.add_argument(flag, type=type(f.default), default=f.default, **extra)
    ap.add_argument("--live-keep", action="store_true",
                    help="also keep every snapshot in live/snaps/ for a full-history time-lapse")
    ap.add_argument("--live-every", type=int, default=0,
                    help="write a live snapshot every N steps for scripts/13_live_view.py (0 = off)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = EvolutionConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(c)})
    out = run_dir(a.run)
    dev = torch.device(a.device) if a.device else pick_device()

    init = a.init
    if init is None:
        init = "gcnet_refined2.pt" if os.path.exists(os.path.join(out, "gcnet_refined2.pt")) \
            else "gcnet_refined.pt"
    ck = torch.load(os.path.join(out, init), map_location=dev)
    model = GCNet(); model.load_state_dict(ck["state_dict"]); model = model.to(dev)
    print(f"device={dev} init={init} cfg={dataclasses.asdict(cfg)}")
    Xtr, Ttr, Xv, Tv, _ = load_pool(out, cfg)
    flight = FlightConfig()

    if a.calibrate:
        l0, rows = calibrate(model, Xtr, Ttr, cfg, flight, dev, SIGMAS,
                             n=a.calib_n, draws=a.calib_draws)
        save_json(os.path.join(out, "evolve_calibration.json"),
                  dict(init=init, baseline_loss=l0,
                       sigmas=[dict(sigma=s, loss=l, pct=p) for s, l, p in rows]))
        print("wrote evolve_calibration.json; set EvolutionConfig.sigma0 to the ~1-10%% row")
    else:
        with Timer("evolve") as t:
            model, hist, extra = evolve(model, Xtr, Ttr, Xv, Tv, cfg, flight, dev,
                                       live=LiveWriter(out, "evolve-" + cfg.method, a.live_every, a.live_keep))
        model = model.float()
        torch.save({"state_dict": model.state_dict(), "evolve_config": dataclasses.asdict(cfg),
                    "init": init, **extra}, os.path.join(out, a.out))
        np.savetxt(os.path.join(out, "evolve_history.csv"), hist, delimiter=",", comments="",
                   header="gen,fitness_min,val_pos_km_mean,val_pos_km_median,val_vel_ms_mean,seconds")
        best = int(np.nanargmin(hist[:, 2]))
        save_json(os.path.join(out, "evolve_summary.json"), dict(
            seconds=t.s, device=str(dev), method=cfg.method, init=init,
            config=dataclasses.asdict(cfg), **extra,
            before=dict(pos_km_mean=hist[0, 2], pos_km_median=hist[0, 3], vel_ms_mean=hist[0, 4]),
            best=dict(gen=int(hist[best, 0]), pos_km_mean=hist[best, 2],
                      pos_km_median=hist[best, 3], vel_ms_mean=hist[best, 4]),
            sec_per_gen=t.s / max(1, cfg.generations)))
        print(f"saved {a.out}; best val pos mean {hist[best, 2]:.4g} km at gen {int(hist[best, 0])}")
