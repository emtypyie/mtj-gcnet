"""3D views of closed-loop flights (the simulation is fully 3D; older plots show only the x-y projection).

    python scripts/12_plot_3d.py --run baseline                       # refined vs BC vs expert, zoh
    python scripts/12_plot_3d.py --run baseline --show                # also open a rotatable window
    python scripts/12_plot_3d.py --run baseline --flights 246 421 192 # pick flights by index

Models are looked up in runs/<run>/ first, then in code/checkpoints/.
Picks (unless --flights): best, median and worst flight of the FIRST model by final miss.
Writes runs/<run>/diagnostics/trajectories_3d.png and endgame_3d.png, and copies them to
docs/paper/figures/fig7-trajectories-3d.png and fig8-endgame-3d.png (unless --no-copy).

Frame: Sun-centred frame rotating with the target orbit (target fixed at x = 1.3 AU), the same
frame the network sees. Units: AU, time in years.
"""
import argparse, os, shutil
import numpy as np
import torch
import matplotlib
from _common import run_dir, CODE
from gcnet import dynamics as D
from gcnet.config import FlightConfig
from gcnet.model import GCNet
from gcnet.train import pick_device
from gcnet.closed_loop import fly

YEAR = 365.25 * 86400.0
TU_YR = D.TU / YEAR if hasattr(D, "TU") else 58.13 / 365.25
TARGET = np.array([1.3, 0.0, 0.0])
COLORS = ["#2a6fdb", "#e07b00", "#2e9d4a", "#b03aa8", "#c0392b"]


def load(run, name, dev):
    for p in (os.path.join(run_dir(run), name), os.path.join(CODE, "checkpoints", name)):
        if os.path.exists(p):
            ck = torch.load(p, map_location=dev)
            m = GCNet().to(dev); m.load_state_dict(ck["state_dict"]); m.eval()
            return m
    raise FileNotFoundError(name)


def label(name):
    return {"gcnet_ideal.pt": "BC net", "gcnet_refined.pt": "refined net"}.get(name, name.replace(".pt", ""))


def main():
    f = FlightConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--models", nargs="+", default=["gcnet_refined.pt", "gcnet_ideal.pt"])
    ap.add_argument("--mode", default="zoh", choices=["zoh", "continuous"])
    ap.add_argument("--n", type=int, default=f.n_flights, help="flights scanned to pick best/median/worst")
    ap.add_argument("--flights", type=int, nargs="*", default=None)
    ap.add_argument("--dt", type=float, default=f.dt)
    ap.add_argument("--record-every", type=int, default=5)
    ap.add_argument("--endgame-frac", type=float, default=0.15, help="search window: last fraction of flight")
    ap.add_argument("--endgame-km", type=float, default=4e6, help="zoom shows points closer than this to the target")
    ap.add_argument("--z-exaggerate", type=float, default=4.0, help="vertical exaggeration of the 3D panel (1 = true scale)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--show", action="store_true", help="open an interactive (rotatable) window")
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = torch.device(a.device) if a.device else pick_device()
    run = run_dir(a.run)
    diag = os.path.join(run, "diagnostics"); os.makedirs(diag, exist_ok=True)
    ev = np.load(os.path.join(run, "data_eval.npz"))
    n = min(a.n, len(ev["T64"]))
    x0 = torch.as_tensor(ev["x_start"][:n], device=dev, dtype=torch.float32)
    T = torch.as_tensor(ev["T64"][:n], device=dev, dtype=torch.float32)
    kw = dict(dt=a.dt, mode=a.mode, control_dt=f.control_dt)
    models = [(nm, load(a.run, nm, dev)) for nm in a.models]

    if a.flights:
        picks = list(a.flights)
    else:
        pe0 = fly(models[0][1], x0, T, **kw)["pos_err_km"].cpu().numpy()
        o = np.argsort(pe0)
        picks = [int(o[0]), int(o[len(o) // 2]), int(o[-1])]
    idx = torch.as_tensor(picks, device=dev)

    flown = {}
    for nm, m in models:
        r = fly(m, x0[idx], T[idx], record_every=a.record_every, **kw)
        flown[nm] = (r["trajectory"].numpy().astype(np.float64), r["pos_err_km"].cpu().numpy())
    times = np.arange(next(iter(flown.values()))[0].shape[1]) * a.record_every * a.dt * TU_YR
    est = ev["states"][picks].astype(np.float64)                    # expert samples (k, 100, 6)
    ett = (ev["T64"][picks, None] - ev["time_to_go"][picks]) * TU_YR  # expert sample times (yr)
    Tyr = ev["T64"][picks] * TU_YR

    # ---------------- figure 1: whole flight in 3D + z(t) + distance(t) ----------------
    fig = plt.figure(figsize=(13, 6.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for k, i in enumerate(picks):
        c = COLORS[k % len(COLORS)]
        for j, (nm, _) in enumerate(models):
            tr, pe = flown[nm]
            ax.plot(tr[k, :, 0], tr[k, :, 1], tr[k, :, 2], color=c, lw=1.6 if j == 0 else 0.9,
                    ls="-" if j == 0 else "--", alpha=1 if j == 0 else 0.7,
                    label=f"#{i} {label(nm)} ({pe[k]/1e3:,.0f}k km)")
        ax.plot(est[k, :, 0], est[k, :, 1], est[k, :, 2], "k:", lw=1, alpha=0.8)
        ax.scatter(*est[k, 0, :3], color=c, marker="o", s=25)
    ax.scatter(*TARGET, color="red", marker="*", s=180, label="target (1.3 AU)")
    ax.scatter(0, 0, 0, color="gold", s=90, edgecolor="k", label="Sun")
    allp = np.concatenate([flown[models[0][0]][0][..., :3].reshape(-1, 3), est[..., :3].reshape(-1, 3)])
    span = allp.max(0) - allp.min(0)
    ax.set_box_aspect((span[0], span[1], span[2] * a.z_exaggerate))
    ax.set_xlabel("x (AU)"); ax.set_ylabel("y (AU)"); ax.set_zlabel("z (AU)")
    zx = "" if a.z_exaggerate == 1 else f", z exaggerated x{a.z_exaggerate:g}"
    ax.set_title(f"Closed-loop flights in 3D ({a.mode}); expert dotted\nSun-centred rotating frame{zx}", pad=14)
    ax.view_init(elev=22, azim=-60)
    ax.legend(fontsize=7, loc="upper left")

    axz = fig.add_subplot(2, 2, 2)
    axd = fig.add_subplot(2, 2, 4)
    for k, i in enumerate(picks):
        c = COLORS[k % len(COLORS)]
        m = times <= Tyr[k] + 1e-9
        for j, (nm, _) in enumerate(models):
            tr, _ = flown[nm]
            ls, lw = ("-", 1.5) if j == 0 else ("--", 0.9)
            axz.plot(times[m], tr[k, m, 2], color=c, ls=ls, lw=lw)
            d = np.linalg.norm(tr[k, m, :3] - TARGET, axis=1) * D.AU / 1e3
            axd.semilogy(times[m], np.clip(d, 1, None), color=c, ls=ls, lw=lw)
        axz.plot(ett[k], est[k, :, 2], "k:", lw=1)
        de = np.linalg.norm(est[k, :, :3] - TARGET, axis=1) * D.AU / 1e3
        axd.semilogy(ett[k], np.clip(de, 1, None), "k:", lw=1)
    axz.set_ylabel("z (AU)"); axz.set_title("out-of-plane motion z(t)"); axz.grid(alpha=0.3)
    axd.set_ylabel("distance to target (km)"); axd.set_xlabel("time (years)")
    axd.set_title(f"distance to target (solid: {label(models[0][0])}, dashed: others)"); axd.grid(alpha=0.3, which="both")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p1 = os.path.join(diag, "trajectories_3d.png"); fig.savefig(p1, dpi=150)

    # ---------------- figure 2: endgame zoom around the target ----------------
    fig2 = plt.figure(figsize=(8, 7))
    ax2 = fig2.add_subplot(1, 1, 1, projection="3d")
    to_kkm = D.AU / 1e6   # AU -> thousand km
    for k, i in enumerate(picks):
        c = COLORS[k % len(COLORS)]
        win = (times >= (1 - a.endgame_frac) * Tyr[k]) & (times <= Tyr[k] + 1e-9)
        for j, (nm, _) in enumerate(models):
            tr, pe = flown[nm]
            dk = np.linalg.norm(tr[k, :, :3] - TARGET, axis=1) * D.AU / 1e3
            m = win & (dk < a.endgame_km)
            if not m.any():
                continue
            q = (tr[k, m, :3] - TARGET) * to_kkm
            ax2.plot(q[:, 0], q[:, 1], q[:, 2], color=c, lw=1.8 if j == 0 else 0.9,
                     ls="-" if j == 0 else "--", label=f"#{i} {label(nm)} ({pe[k]/1e3:,.0f}k km)")
            ax2.scatter(*q[-1], color=c, marker="x", s=40)
        de = np.linalg.norm(est[k, :, :3] - TARGET, axis=1) * D.AU / 1e3
        me = (ett[k] >= (1 - a.endgame_frac) * Tyr[k]) & (de < a.endgame_km)
        qe = (est[k, me, :3] - TARGET) * to_kkm
        ax2.plot(qe[:, 0], qe[:, 1], qe[:, 2], "k:", lw=1)
    ax2.scatter(0, 0, 0, color="red", marker="*", s=200, label="target")
    ax2.set_xlabel("Δx (10³ km)"); ax2.set_ylabel("Δy (10³ km)"); ax2.set_zlabel("Δz (10³ km)")
    ax2.set_title(f"Endgame: last {a.endgame_km/1e6:g} million km to the target (true scale)\n"
                  "x = where the flight ends at its optimal time; expert dotted")
    ax2.legend(fontsize=7, loc="upper left")
    lim = a.endgame_km / 1e3
    ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim); ax2.set_zlim(-lim, lim)
    ax2.view_init(elev=25, azim=-50)
    fig2.tight_layout()
    p2 = os.path.join(diag, "endgame_3d.png"); fig2.savefig(p2, dpi=150)
    print("flights:", picks)
    for nm in flown:
        print(f"  {label(nm)}: final miss km =", np.round(flown[nm][1]).astype(int).tolist())
    print("wrote", p1, "and", p2)

    if not a.no_copy:
        figs = os.path.join(os.path.dirname(CODE), "docs", "paper", "figures")
        os.makedirs(figs, exist_ok=True)
        shutil.copy(p1, os.path.join(figs, "fig7-trajectories-3d.png"))
        shutil.copy(p2, os.path.join(figs, "fig8-endgame-3d.png"))
        print("copied to", figs)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
