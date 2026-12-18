"""Time-margin pipeline, training: BC + Neural-ODE refinement + Adam polish + held-out flights.

    # margin arm (MarginNet, MSE-free cosine BC on the direction), warm from the big refined net
    python scripts/19_margin_pilot.py --arm 1.10 --data-run big_m110 --warm gcnet_big_refined2.pt \
        --device cuda --epochs 80 --lr 2e-4 --iterations 300 --batch-flights 256 --tag _warm
    # Adam polish at fine dt (loads refined.pt, writes polished.pt)
    python scripts/19_margin_pilot.py --arm 1.10 --data-run big_m110 --polish 150 --device cuda \
        --batch-flights 256 --tag _warm
    # second training seed (same warm start, different split/shuffle/refine batches): add --seed 1 --tag _warm_s1
    # time-optimal control arm (GCNet, cosine BC), data runs/cloud_t100
    python scripts/19_margin_pilot.py --arm 1.00
Writes runs/cloud_margin/arm<arm><tag>/{bc.pt, refined.pt, polished.pt, log.json}.
Every run ends by flying --fly-n held-out starts at their own (margin) time and reporting
median/mean miss, velocity and % of flights with final miss < --tol-km (frozen: 300,000 km).
"""
import argparse, dataclasses, os, time
import numpy as np
import torch
from _common import run_dir, save_json, CODE
from gcnet.model import GCNet
from gcnet.margin import MarginNet, train_bc, from_gcnet
from gcnet.refine import refine
from gcnet.closed_loop import fly
from gcnet.config import RefineConfig, FlightConfig
from gcnet.live import LiveWriter


def eval_flights(model, data_dir, dev, n, tol_km, dt, control_dt):
    ev = np.load(os.path.join(data_dir, "data_eval.npz"))
    x0 = torch.as_tensor(ev["x_start"][:n], device=dev, dtype=torch.float32)
    T = torch.as_tensor(ev["T64"][:n], device=dev, dtype=torch.float32)
    model = model.to(dev).eval()
    res = fly(model, x0, T, dt=dt, mode="zoh", control_dt=control_dt)
    p, v = res["pos_err_km"].cpu(), res["vel_err_ms"].cpu()
    ok = torch.isfinite(p)
    return dict(n=int(p.numel()), diverged=int((~ok).sum()),
                pos_median=float(p[ok].median()), pos_mean=float(p[ok].mean()),
                pos_p95=float(p[ok].quantile(0.95)),
                vel_median=float(v[ok].median()), vel_mean=float(v[ok].mean()),
                pct_arrived=float((p[ok] <= tol_km).float().mean()), tol_km=tol_km)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="1.00")
    ap.add_argument("--data-run", default=None, help="run dir holding data_{train,eval}.npz (default cloud_margin/k<arm>)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--batch-flights", type=int, default=128)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--warm", default=None, help="warm start from this GCNet checkpoint (e.g. gcnet_big_refined2.pt), "
                    "keeping its input normalisation; BC then fine-tunes with --lr")
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0, help="training seed (BC split/shuffle, refine batches); "
                    "seed 0 = the original runs")
    ap.add_argument("--polish", type=int, default=0, help="Adam polish iterations on refined.pt; skips BC + line search")
    ap.add_argument("--polish-dt", type=float, default=0.01, help="RK4 step for the Adam polish (stage 2b uses 0.01)")
    ap.add_argument("--fly-n", type=int, default=500)
    ap.add_argument("--tol-km", type=float, default=300000.0)
    ap.add_argument("--fly-dt", type=float, default=0.01)
    ap.add_argument("--control-dt", type=float, default=0.05)
    ap.add_argument("--run", default=None, help="run dir for live snapshots (e.g. big_m110); default = --data-run")
    ap.add_argument("--live-every", type=int, default=0,
                    help="write a live snapshot every N steps for scripts/13_live_view.py (0 = off)")
    ap.add_argument("--live-keep", action="store_true",
                    help="also keep every snapshot in live/snaps/ for a full-history time-lapse")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                       if a.device == "auto" else a.device)
    if dev.type == "cpu":
        torch.set_num_threads(a.threads)
    out = run_dir(os.path.join("cloud_margin", f"arm{a.arm}{a.tag}"))
    live_run = run_dir(a.run) if a.run else (run_dir(a.data_run) if a.data_run else out)
    if a.arm == "1.00":
        data_dir = run_dir(a.data_run) if a.data_run else run_dir("cloud_t100")
        tr = np.load(os.path.join(data_dir, "data_train.npz"))
        S, Y = tr["states"].reshape(-1, 6), tr["dirs"].reshape(-1, 3)
        n_narrow = len(tr["T64"]) // 2   # first half = delta 1e-3 bundle
        model, loss = GCNet(), "cos"
    else:
        data_dir = run_dir(a.data_run) if a.data_run else run_dir(os.path.join("cloud_margin", f"k{float(a.arm):.2f}"))
        tr = np.load(os.path.join(data_dir, "data_train.npz"))
        S, Y = tr["states"].reshape(-1, 6), tr["u"].reshape(-1, 3) / float(tr["g"])   # unit directions
        n_narrow = int(tr["n_narrow"])
        model, loss = MarginNet(g=float(tr["g"])), "cos"

    if a.polish:
        ck = torch.load(os.path.join(out, "refined.pt"), map_location="cpu")
        model.load_state_dict(ck["state_dict"]); model.eval()
        cfg = RefineConfig(iterations=a.polish, batch_flights=a.batch_flights, n_val=200, val_every=20,
                           optimizer="adam", lr=3e-7, dt=a.polish_dt, seed=a.seed)
        t0 = time.time()
        model, hist = refine(model, tr["x_start"][:n_narrow], tr["T64"][:n_narrow], cfg, FlightConfig(), dev,
                             live=LiveWriter(live_run, "polish", a.live_every, a.live_keep))
        torch.save({"state_dict": model.state_dict(), "arm": a.arm, "kind": type(model).__name__},
                   os.path.join(out, "polished.pt"))
        np.savetxt(os.path.join(out, "polish_history.csv"), hist, delimiter=",")
        ev = eval_flights(model, data_dir, dev, a.fly_n, a.tol_km, a.fly_dt, a.control_dt)
        save_json(os.path.join(out, "polish_log.json"), dict(seconds=time.time() - t0, cfg=dataclasses.asdict(cfg),
                  val_before=hist[0].tolist(), val_last=hist[-1].tolist(), eval=ev))
        print(f"polish done {time.time()-t0:.0f}s eval {ev}", flush=True)
        raise SystemExit

    if a.warm:
        gc = GCNet(); gc.load_state_dict(torch.load(os.path.join(CODE, "checkpoints", a.warm), map_location="cpu")["state_dict"])
        model = gc if a.arm == "1.00" else from_gcnet(gc, model.g.item())
    model = model.to(dev)
    t0 = time.time()
    model, bc_val = train_bc(S, Y, model, loss=loss, epochs=a.epochs, lr=a.lr, keep_norm=bool(a.warm),
                            seed=a.seed)
    t_bc = time.time() - t0
    torch.save({"state_dict": model.state_dict(), "arm": a.arm, "kind": type(model).__name__}, os.path.join(out, "bc.pt"))
    print(f"BC done {t_bc:.0f}s val {bc_val:.3e}", flush=True)
    cfg = RefineConfig(iterations=a.iterations, batch_flights=a.batch_flights, n_val=200, val_every=20,
                       seed=a.seed)
    x0, T = tr["x_start"][:n_narrow], tr["T64"][:n_narrow]
    t0 = time.time()
    model, hist = refine(model, x0, T, cfg, FlightConfig(), dev,
                         live=LiveWriter(live_run, "refine", a.live_every, a.live_keep))
    t_ref = time.time() - t0
    torch.save({"state_dict": model.state_dict(), "arm": a.arm, "kind": type(model).__name__}, os.path.join(out, "refined.pt"))
    np.savetxt(os.path.join(out, "refine_history.csv"), hist, delimiter=",")
    ev = eval_flights(model, data_dir, dev, a.fly_n, a.tol_km, a.fly_dt, a.control_dt)
    save_json(os.path.join(out, "log.json"), dict(arm=a.arm, device=str(dev), bc_seconds=t_bc, bc_val=bc_val,
              refine_seconds=t_ref, refine_cfg=dataclasses.asdict(cfg), val_before=hist[0].tolist(),
              val_last=hist[-1].tolist(), n_pool=int(len(T)), threads=a.threads, eval=ev))
    print(f"refine done {t_ref:.0f}s eval {ev}", flush=True)
