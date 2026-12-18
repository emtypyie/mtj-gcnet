"""Status figure (13 Dec 2026): trajectories + miss statistics of the best result per setup,
scored at the frozen tolerance (per-flight final miss < 300,000 km).

    python scripts/28_stats_figure.py --run big --n 200

Flown here (T x1.00 task, zoh, dt 0.01, the shared held-out starts):
  float net (gcnet_big_refined2), clean 14-bit chip, chip-aware 8-bit net (gcnet_big_hw_w8) on an
  ideal 8-bit chip and on the mitigated chip (spread 1 %, read noise 0.5 %, DAC 10, ADC 12,
  per-column ADC range). Not re-flown (their nets are not on main): the T x1.10 margin pilot and
  the per-chip calibrated chip; their numbers are copied from the review notes and drawn hatched.
Writes docs/review/figures/2026-12-13-status.png.
"""
import argparse, dataclasses, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import run_dir, CODE
from gcnet import dynamics as D
from gcnet.config import MTJConfig
from gcnet.model import GCNet
from gcnet.mtj import MTJGCNet
from gcnet.closed_loop import fly

TOL = 300_000.0
TARGET = np.array([1.3, 0.0, 0.0])
YEAR = 365.25 * 86400.0
TU_YR = (D.TU / YEAR) if hasattr(D, "TU") else 58.13 / 365.25
# reference categorical palette (dataviz skill), fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(name):
    for p in (name, os.path.join(CODE, "checkpoints", name)):
        if os.path.isfile(p):
            m = GCNet(); m.load_state_dict(torch.load(p, map_location="cpu")["state_dict"]); m.eval()
            return m
    raise FileNotFoundError(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="big")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(CODE, "..", "docs", "review", "figures", "2026-12-13-status.png"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rd = run_dir(a.run)
    ev, tr = np.load(os.path.join(rd, "data_eval.npz")), np.load(os.path.join(rd, "data_train.npz"))
    n = min(a.n, len(ev["T64"]))
    x0 = torch.as_tensor(ev["x_start"][:n]).float(); T = torch.as_tensor(ev["T64"][:n]).float()
    S = tr["states"].reshape(-1, 6)
    X = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()
    kw = dict(dt=0.01, mode="zoh", control_dt=0.05)

    ref, hw = load("gcnet_big_refined2.pt"), load("gcnet_big_hw_w8.pt")
    ideal = dataclasses.replace(MTJConfig(), tmr=1.5, device_sigma=0.0, read_noise=0.0, dac_bits=None, adc_bits=None)
    mitig = dataclasses.replace(MTJConfig(), tmr=1.5, device_sigma=0.01, read_noise=0.005, dac_bits=10, adc_bits=12)
    with torch.no_grad():
        setups = [
            ("Float net (no chip)", ref),
            ("Clean 14-bit chip", MTJGCNet(ref, dataclasses.replace(ideal, weight_bits=14), X, chip_seed=0)),
            ("Chip-aware net, ideal 8-bit chip", MTJGCNet(hw, ideal, X, chip_seed=0)),
            ("Chip-aware net, mitigated chip", MTJGCNet(hw, mitig, X, chip_seed=0, adc_range="column")),
        ]
        flown = []
        for name, pol in setups:
            r = fly(pol, x0, T, **kw)
            flown.append((name, r["x_final"].numpy(), r["pos_err_km"].numpy()))
            print(f"{name}: median {np.median(flown[-1][2]):.4g} km, arrived {100*np.mean(flown[-1][2] < TOL):.0f}%")
        pe0 = flown[0][2]
        k = int(np.argsort(pe0)[len(pe0) // 2])          # the float net's median flight
        trajs = []
        for name, pol in setups:
            rr = fly(pol, x0[k:k + 1], T[k:k + 1], record_every=5, **kw)
            trajs.append(rr["trajectory"][0].numpy())
    reported = [("T x1.10 margin pilot, ideal 8-bit chip *", 57.0, 276e3),
                ("Per-chip calibrated, 1% spread (best chip) *", 40.0, 322e3)]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], hspace=0.42, wspace=0.55)
    fig.suptitle("MTJ-chip G&CNET: where we stand (13 Dec 2026). Success = final miss < 300,000 km per flight",
                 fontsize=13, x=0.02, ha="left")

    # 3D trajectories of one start (the float net's median flight)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    est = ev["states"][k].astype(np.float64)
    ax.plot(est[:, 0], est[:, 1], est[:, 2], ls=":", color=INK2, lw=1.2, label="expert (optimal)")
    for i, (tj, (name, _, pe)) in enumerate(zip(trajs, flown)):
        ax.plot(tj[:, 0], tj[:, 1], tj[:, 2], color=C[i], lw=2 if i == 0 else 1.4,
                label=f"{name}: miss {pe[k]/1e3:,.0f}k km")
    ax.scatter(*est[0, :3], color=INK, s=20)
    ax.scatter(*TARGET, color=INK, marker="*", s=160, label="target (1.3 AU)")
    ax.scatter(0, 0, 0, color="#f2a600", s=80, edgecolor=INK, lw=0.5, label="Sun")
    allp = np.concatenate([t[:, :3] for t in trajs] + [est[:, :3]])
    span = np.ptp(allp, 0); ax.set_box_aspect((span[0], span[1], max(span[2] * 4, 1e-3)))
    ax.set_xlabel("x (AU)"); ax.set_ylabel("y (AU)"); ax.set_zlabel("z (AU, x4)")
    ax.set_title(f"One held-out flight (#{k}, the float net's median), rotating frame", loc="left")
    ax.view_init(elev=24, azim=-62)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)

    # distance to target over time, same flight
    axd = fig.add_subplot(gs[0, 1])
    for i, (tj, (name, _, _)) in enumerate(zip(trajs, flown)):
        t = np.arange(len(tj)) * 5 * 0.01 * TU_YR
        d = np.linalg.norm(tj[:, :3] - TARGET, axis=1) * D.AU / 1e3
        axd.semilogy(t, np.clip(d, 1e3, None), color=C[i], lw=2 if i == 0 else 1.4)
    axd.axhline(TOL, color=INK, lw=1, ls="--"); axd.text(0.1, TOL * 1.25, "300k km tolerance", color=INK2, fontsize=8)
    axd.set_xlabel("time (years)"); axd.set_ylabel("distance to target (km)")
    axd.set_title("Same flight: distance to target", loc="left"); axd.grid(color=GRID, which="major")

    # endgame: final positions of all flights, top-down around the target
    axe = fig.add_subplot(gs[1, 1])
    kkm = D.AU / 1e9   # AU -> million km
    lim = 3.0
    for i, (name, xf, pe) in enumerate(flown):
        dx, dy = (xf[:, 0] - TARGET[0]) * kkm, (xf[:, 1] - TARGET[1]) * kkm
        inside = (np.abs(dx) < lim) & (np.abs(dy) < lim)
        axe.scatter(dx[inside], dy[inside], s=10, color=C[i], alpha=0.75, edgecolor="white", lw=0.4)
    axe.add_patch(plt.Circle((0, 0), TOL / 1e6, fill=False, color=INK, lw=1, ls="--"))
    axe.scatter(0, 0, marker="*", s=120, color=INK)
    axe.set_xlim(-lim, lim); axe.set_ylim(-lim, lim); axe.set_aspect("equal")
    axe.set_xlabel("x offset from target (million km)"); axe.set_ylabel("y offset (million km)")
    axe.set_title(f"Final positions of {n} flights (dashed = 300k km)\n(flights beyond ±3M km not shown)", loc="left")
    axe.grid(color=GRID)

    # bars: % arrived and median miss (two charts, one axis each)
    short = {"Float net (no chip)": "Float net\n(no chip)", "Clean 14-bit chip": "Clean 14-bit\nchip",
             "Chip-aware net, ideal 8-bit chip": "Chip-aware net,\nideal 8-bit chip",
             "Chip-aware net, mitigated chip": "Chip-aware net,\nmitigated chip",
             reported[0][0]: "Margin T x1.10 pilot,\nideal 8-bit chip *", reported[1][0]: "Per-chip calibrated,\n1% spread, best chip *"}
    names = [short[f[0]] for f in flown] + [short[r[0]] for r in reported]
    pct = [100 * np.mean(f[2] < TOL) for f in flown] + [r[1] for r in reported]
    med = [np.median(f[2]) for f in flown] + [r[2] for r in reported]
    y = np.arange(len(names))[::-1]
    for row, vals, title in [(0, pct, "% of flights arriving (< 300k km)"), (1, med, "Median miss (km, log scale)")]:
        axb = fig.add_subplot(gs[row, 2])
        for i, v in enumerate(vals):
            rep = i >= len(flown)
            axb.barh(y[i], v, height=0.62, color=C[i], alpha=0.55 if rep else 1.0,
                     hatch="//" if rep else None, edgecolor="white", lw=2)
            txt = f"{v:.0f}%" if row == 0 else (f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.0f}k")
            axb.text(v * (1.02 if row == 0 else 1.15) + (1 if row == 0 else 0), y[i], txt, va="center", fontsize=8.5,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        if row == 1:
            axb.set_xscale("log"); axb.axvline(TOL, color=INK, lw=1, ls="--")
            axb.set_xlim(5e4, 3e8)
        else:
            axb.set_xlim(0, 110)
        axb.set_yticks(y); axb.set_yticklabels(names, fontsize=8)
        axb.set_title(title, loc="left"); axb.grid(axis="x", color=GRID); axb.set_axisbelow(True)
        for s in ("top", "right"):
            axb.spines[s].set_visible(False)
    fig.text(0.02, 0.015,
             f"Flown here: {n} held-out starts, zoh, dt 0.01, chip seed 0, T x1.00 task. * Hatched = reported in "
             "docs/review/2026-12-13-noise-immunity.md (100 flights, small-data T x1.10 net; per-chip result is the "
             "best of 4 chips, no read noise), not re-flown. Float net 134.5k km median on 500 starts.",
             fontsize=8, color=INK2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("saved", a.out)
