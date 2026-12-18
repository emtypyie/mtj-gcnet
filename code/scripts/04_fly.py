"""Step 4: fly the trained network in closed loop from held-out start states (batched, GPU if available).

    python scripts/04_fly.py --run baseline --n 500
Also flies the *expert* (exact optimal control from the costates) as a sanity check
of the integrator. Output: runs/<run>/flight_summary.json, flight_errors.csv
"""
import argparse, os
import numpy as np
import torch
from _common import run_dir, save_json, Timer
from gcnet.config import FlightConfig
from gcnet.model import GCNet
from gcnet.train import pick_device
from gcnet.closed_loop import fly, fly_expert, summarise

if __name__ == "__main__":
    f = FlightConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--n", type=int, default=f.n_flights)
    ap.add_argument("--dt", type=float, default=f.dt)
    ap.add_argument("--mode", default=f.mode, choices=["continuous", "zoh"])
    ap.add_argument("--control-dt", type=float, default=f.control_dt)
    ap.add_argument("--model", default="gcnet_ideal.pt", help="checkpoint in runs/<run>/, e.g. gcnet_refined.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--float64", action="store_true", help="double precision flights (slower)")
    a = ap.parse_args()
    out = run_dir(a.run)
    dev = torch.device(a.device) if a.device else pick_device()
    dt_ = torch.float64 if a.float64 else torch.float32
    ck = torch.load(os.path.join(out, a.model), map_location=dev)
    model = GCNet().to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
    model = model.to(dt_)
    ev = np.load(os.path.join(out, "data_eval.npz"))
    n = min(a.n, len(ev["T"]))
    x0 = torch.as_tensor(ev["x_start"][:n], device=dev, dtype=dt_)
    T = torch.as_tensor(ev["T64"][:n], device=dev, dtype=dt_)
    with Timer(f"closed-loop flights ({n}, {a.mode}, dt={a.dt})") as t:
        res = fly(model, x0, T, dt=a.dt, mode=a.mode, control_dt=a.control_dt)
    s = summarise(res); s.update(seconds=t.s, device=str(dev), mode=a.mode, dt=a.dt)
    print("network :", s)
    if "lam_start" in ev.files:
        x0d = torch.as_tensor(ev["x_start"][:n], device=dev, dtype=torch.float64)
        lam0 = torch.as_tensor(ev["lam_start"][:n], device=dev, dtype=torch.float64)
        with Timer("expert flights (integrator check, float64)"):
            ex = fly_expert(x0d, lam0, T.to(torch.float64), dt=a.dt)
        se = summarise(ex)
        print("expert  :", se)
        s["expert_check"] = se
    tag = a.mode if a.model == "gcnet_ideal.pt" else f"{a.mode}_{os.path.splitext(a.model)[0]}"
    s["model"] = a.model
    np.savetxt(os.path.join(out, f"flight_errors_{tag}.csv"),
               np.stack([res["pos_err_km"].cpu().numpy(), res["vel_err_ms"].cpu().numpy()], 1),
               delimiter=",", header="pos_err_km,vel_err_ms", comments="")
    save_json(os.path.join(out, f"flight_summary_{tag}.json"), s)
