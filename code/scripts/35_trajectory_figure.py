"""Trajectories + misses of the margin net on one 0.5%-spread chip, before and after per-chip
calibration (14 Dec 2026). Flies 100 held-out starts (eval 500-599) per setup:
  ideal 8-bit chip; chip 13 at 0.5% spread uncalibrated; the same chip calibrated (no read noise);
  calibrated + 0.05% read noise (= 0.5% over 100 averaged reads); calibrated chip warmed +5 C
  with no correction.
Writes docs/review/figures/2026-12-14-trajectories.png. ~30 min on 4 CPU threads (the calibration).
"""
import dataclasses, importlib.util, math, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import CODE, run_dir
from gcnet import dynamics as D, robust as R, immunity as I
from gcnet.config import MTJConfig
from gcnet.margin import MarginNet

spec = importlib.util.spec_from_file_location("ct", os.path.join(CODE, "scripts", "33_calib_temp.py"))
ct = importlib.util.module_from_spec(spec); spec.loader.exec_module(ct)
TOL = 300_000.0
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#9aa3ad", "#00b894", "#f2a600", "#ee7fac"]
OUT = os.path.join(CODE, "..", "docs", "review", "figures", "2026-12-14-trajectories.png")


def fly_record(policy, x0, T, dt=0.01, control_dt=0.05, every=5):
    """robust.fly_tv, keeping every `every`-th state."""
    x = x0.clone(); t = torch.zeros_like(T); u = policy(x, T - t)
    nxt = torch.zeros_like(t) + control_dt; path = [x.clone()]
    for i in range(int(math.ceil(T.max().item() / dt))):
        h = torch.clamp(T - t, min=0.0, max=dt)
        if not torch.any(h > 0):
            break
        hb = h[:, None]
        k1 = R._rhs(x, u); k2 = R._rhs(x + 0.5 * hb * k1, u)
        k3 = R._rhs(x + 0.5 * hb * k2, u); k4 = R._rhs(x + hb * k3, u)
        x = x + hb / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4); t = t + h
        due = t >= nxt - 1e-12
        if torch.any(due):
            u = torch.where(due[:, None], policy(x, T - t), u); nxt = torch.where(due, nxt + control_dt, nxt)
        if i % every == 0:
            path.append(x.clone())
    path.append(x.clone())
    return torch.stack(path, 1)


if __name__ == "__main__":
    torch.set_num_threads(4)
    ck = torch.load(os.path.join(CODE, "runs", "big_m110", "gcnet_m110_hw_w8.pt"), map_location="cpu")
    net = MarginNet(g=float(ck["state_dict"]["g"])); net.load_state_dict(ck["state_dict"]); net.eval()
    rd = run_dir("big_m110")
    ev, tr = np.load(os.path.join(rd, "data_eval.npz")), np.load(os.path.join(rd, "data_train.npz"))
    sl = slice(500, 600)
    X0 = torch.as_tensor(ev["x_start"][sl]).float(); T = torch.as_tensor(ev["T64"][sl]).float()
    S = tr["states"].reshape(-1, 6)
    xcal = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()
    n = int(tr["n_narrow"]) if "n_narrow" in tr else len(tr["T64"]) // 2
    Xtr = torch.as_tensor(tr["x_start"][:n]).float(); Ttr = torch.as_tensor(tr["T64"][:n]).float()
    base = dataclasses.replace(MTJConfig(), weight_bits=8, tmr=1.5, read_noise=0.0, dac_bits=None, adc_bits=None)
    ideal = I.build_chip(net, dataclasses.replace(base, device_sigma=0.0), xcal, seed=13)
    chip = I.build_chip(net, dataclasses.replace(base, device_sigma=0.005), xcal, seed=13)

    def run(c, name, rn=0.0):
        for lay in c.layers:
            if hasattr(lay, "Gc"):
                lay.cfg = dataclasses.replace(lay.cfg, read_noise=rn)
        torch.manual_seed(0)
        with torch.no_grad():
            P = fly_record(R.raw_policy(c, net), X0, T)
        xf = P[:, -1].numpy(); tgt = np.asarray(D.X_TARGET)
        miss = np.linalg.norm(xf[:, :3] - tgt[:3], axis=1) * D.AU / 1e3
        print(f"{name}: median {np.median(miss):.4g} km, {100*np.mean(miss < TOL):.0f}% arrive", flush=True)
        return name, P.numpy(), miss

    CACHE = os.path.join(rd, "traj35.npz")
    if os.path.isfile(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        res = [(str(nm), P, m) for nm, P, m in zip(z["names"], z["paths"], z["miss"])]
    else:
      res = [run(ideal, "Ideal 8-bit chip"), run(chip, "0.5% spread, not calibrated")]
      chip = I.chip_finetune(chip, net, Xtr, Ttr, iters=300, lr=1e-5, batch=64, seed=13, log=None, exact=True)
      res += [run(chip, "0.5% spread, calibrated"),
            run(chip, "Calibrated + read noise, 100 reads", rn=0.0005)]
      ct.set_temperature(chip, 30.0, False)
      res += [run(chip, "Calibrated, +5 °C, no correction")]

      np.savez_compressed(CACHE, names=np.array([r[0] for r in res]), paths=np.stack([r[1] for r in res]),
                          miss=np.stack([r[2] for r in res]))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], hspace=0.42, wspace=0.45)
    fig.suptitle("One 0.5%-spread MTJ chip (#13): trajectories and misses before and after per-chip calibration",
                 x=0.02, ha="left", fontsize=13)
    tgt = np.asarray(D.X_TARGET)[:3]
    k = int(np.argsort(res[2][2])[len(res[2][2]) // 2])     # calibrated chip's median flight
    # top-down trajectories of flight k
    ax = fig.add_subplot(gs[:, 0])
    est = ev["states"][500 + k]
    ax.plot(est[:, 0], est[:, 1], ls=":", color=INK2, lw=1.4, label="expert (optimal)")
    for i, (name, P, miss) in enumerate(res):
        ax.plot(P[k, :, 0], P[k, :, 1], color=C[i], lw=2.2 if i == 2 else 1.4,
                label=f"{name}: miss {miss[k]/1e3:,.0f}k km")
    ax.scatter(*est[0, :2], color=INK, s=20); ax.scatter(*tgt[:2], color=INK, marker="*", s=180, label="target")
    ax.scatter(0, 0, color="#f2a600", s=90, edgecolor=INK, lw=0.5, label="Sun")
    ax.set_aspect("equal"); ax.set_xlabel("x (AU)"); ax.set_ylabel("y (AU)"); ax.grid(color=GRID)
    ax.set_title(f"Held-out flight #{500 + k} (the calibrated chip's median flight), top-down", loc="left")
    ax.legend(fontsize=7.8, loc="lower left", frameon=False)
    # distance to target over time, flight k
    axd = fig.add_subplot(gs[0, 1])
    for i, (name, P, _) in enumerate(res):
        d = np.linalg.norm(P[k, :, :3] - tgt, axis=1) * D.AU / 1e3
        tt = np.linspace(0, float(T[k]) * D.TU / (365.25 * 86400) if hasattr(D, "TU") else 1, len(d))
        axd.semilogy(tt, np.clip(d, 1e3, None), color=C[i], lw=2.2 if i == 2 else 1.4)
    axd.axhline(TOL, color=INK, lw=1, ls="--"); axd.text(0.02, TOL * 1.3, "300k km", color=INK2, fontsize=8,
                                                        transform=axd.get_yaxis_transform())
    axd.set_xlabel("time (years)" if hasattr(D, "TU") else "time (fraction of flight)")
    axd.set_ylabel("distance to target (km)"); axd.grid(color=GRID)
    axd.set_title("Same flight: distance to target", loc="left")
    # final positions
    axe = fig.add_subplot(gs[1, 1]); lim = 1.0
    for i in [3, 0, 2, 1, 4]:
        name, P, _ = res[i]
        dx, dy = (P[:, -1, 0] - tgt[0]) * D.AU / 1e9, (P[:, -1, 1] - tgt[1]) * D.AU / 1e9
        m = (np.abs(dx) < lim) & (np.abs(dy) < lim)
        axe.scatter(dx[m], dy[m], s=10, color=C[i], alpha=0.8, edgecolor="white", lw=0.3)
    axe.add_patch(plt.Circle((0, 0), TOL / 1e6, fill=False, color=INK, lw=1, ls="--"))
    axe.scatter(0, 0, marker="*", s=120, color=INK)
    axe.set_xlim(-lim, lim); axe.set_ylim(-lim, lim); axe.set_aspect("equal"); axe.grid(color=GRID)
    axe.set_xlabel("x offset from target (million km)"); axe.set_ylabel("y offset (million km)")
    axe.set_title("Final positions, 100 flights each (dashed = 300k km)\n(uncalibrated and +5 °C flights all land beyond ±1M km)", loc="left")
    # bars
    names = [r[0] for r in res]; y = np.arange(len(res))[::-1]
    for row, vals, title in [(0, [100 * np.mean(r[2] < TOL) for r in res], "% of flights arriving (< 300k km)"),
                             (1, [np.median(r[2]) for r in res], "Median miss (km, log scale)")]:
        axb = fig.add_subplot(gs[row, 2])
        for i, v in enumerate(vals):
            axb.barh(y[i], v, height=0.62, color=C[i], edgecolor="white", lw=2)
            txt = f"{v:.0f}%" if row == 0 else (f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.0f}k")
            axb.text(v * (1.0 if row == 0 else 1.15) + (1.5 if row == 0 else 0), y[i], txt, va="center", fontsize=8.5)
        if row:
            axb.set_xscale("log"); axb.axvline(TOL, color=INK, lw=1, ls="--"); axb.set_xlim(3e4, 1e9)
        else:
            axb.set_xlim(0, 115)
        axb.set_yticks(y); axb.set_yticklabels([s.replace(", ", ",\n", 1).replace(" + ", "\n+ ", 1) for s in names], fontsize=8)
        axb.set_title(title, loc="left"); axb.grid(axis="x", color=GRID); axb.set_axisbelow(True)
        for s in ("top", "right"):
            axb.spines[s].set_visible(False)
    fig.text(0.02, 0.012, "8-bit chip-aware margin net (T x1.10), chip seed 13, ideal DAC/ADC, held-out starts 500-599, "
             "zoh dt 0.01. Calibration = measure every cell, fine-tune the net to this chip (300 steps), re-program.",
             fontsize=8, color=INK2)
    fig.savefig(OUT, dpi=150, bbox_inches="tight"); print("saved", OUT)
