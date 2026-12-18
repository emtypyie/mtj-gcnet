"""RQ3: asymmetric MTJ write errors vs a matched symmetric baseline, flown closed-loop.

Uses the gap E error model (gcnet/mtj_errors.py, docs/gap-E-error-model.md). For every setting
and chip seed it builds the asymmetric chip and, with --twin, its matched symmetric twin (same
realised flip count, i.i.d. flips, no direction) on the same chip seed, then flies both.

    python scripts/16_mtj_errors.py --selftest                       # error-model self-test (no data needed)
    python scripts/16_mtj_errors.py --run baseline --set weight_bits=14 adc_bits=none dac_bits=none \\
        --wer 1e-3 1e-2 --wer-ratio 0.01 1 100 --programming overwrite reset_then_write \\
        --encoding differential reference --twin --chips 5 --n 100 --out rq3_pilot
    # Ray 2604.22574 nominal rates (0.003 P->AP, 0.09 AP->P), no matching:
    python scripts/16_mtj_errors.py --set ber_match=none --wer 0.003 --wer-ratio 30 --programming overwrite
    # top-slice write protection (k slices protected at a rate factor, 0.0 = perfect verify):
    python scripts/16_mtj_errors.py --run big --wer 1e-6 1e-5 --protect-top-slices 0 1 2 3 \\
        --protect-factor 0.0 --twin --chips 100 --n 100 --tol-km 300000 --out rq3_prot

--set takes any MTJConfig field (key=value; none = None). Grid flags take several values.
Scoring (frozen 13 Dec): a flight arrives if its miss is under --tol-km (default 300,000 km); a
chip is scored by the % of its flights that arrive (pct_arrived), with the median as a backup.
Output: runs/<run>/mtj_sweep/<out>.csv (resumable; same chip seeds as 14_mtj_sweep.py).
"""
import argparse
import csv
import dataclasses
import itertools
import json
import os
import time

import numpy as np
import torch

from _common import CODE, run_dir  # noqa: F401  (sets sys.path)
from gcnet.config import FlightConfig, MTJConfig
from gcnet.model import GCNet
from gcnet.margin import MarginNet
from gcnet import robust as R
from gcnet.mtj import MTJGCNet
from gcnet.mtj_errors import ReadDisturb, selftest, symmetric_twin, weight_shift_report
from gcnet.closed_loop import fly

GRID = [  # (flag, MTJConfig field, type)
    ("wer", "wer_mean", float),
    ("wer-ratio", "wer_ratio", float),
    ("programming", "programming", str),
    ("encoding", "encoding", str),
    ("wer-sigma", "wer_lognormal_sigma", float),
    ("backhop-frac", "backhop_frac", float),
    ("read-disturb", "read_disturb_p", float),
    ("read-disturb-dir", "read_disturb_dir", str),
    ("protect-top-slices", "protect_top_slices", int),
    ("protect-factor", "protect_factor", float),
]


def parse_set(items, base):
    kw = {}
    types = {f.name: f.type for f in dataclasses.fields(base)}
    for it in items:
        k, v = it.split("=", 1)
        if k not in types:
            raise SystemExit(f"--set: {k} is not an MTJConfig field")
        cur = getattr(base, k)
        if v.lower() in ("none", "ideal"):
            kw[k] = None
        elif isinstance(cur, bool):
            kw[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int) or (cur is None and v.lstrip("-").isdigit()):
            kw[k] = int(v)
        elif isinstance(cur, float):
            kw[k] = float(v)
        else:
            kw[k] = v
    return kw


def load_net(run, name, dev, margin=None):
    for p in (name, os.path.join(run_dir(run), name), os.path.join(CODE, "checkpoints", name)):
        if os.path.isfile(p):
            ck = torch.load(p, map_location=dev)
            m = (MarginNet(g=margin) if margin is not None else GCNet()).to(dev); m.load_state_dict(ck["state_dict"]); m.eval()
            return m, p
    raise FileNotFoundError(f"{name} not in ., runs/{run}/ or checkpoints/")


def cos_err(a, b):
    return 1.0 - (a * b).sum(-1)


def protect_cost(chip, k):
    """(cells in the top-k slices, total cells) of a built chip, for the protection cost."""
    tot = top = 0
    for lay in chip.layers:
        if not hasattr(lay, "K"):
            continue
        tot += lay.want_P.numel()
        top += lay.want_P[:, max(0, lay.K - k):].numel()
        if lay.cfg.encoding == "reference":      # the reference column is programmed too
            tot += lay.ref_is_P.numel()
            top += lay.ref_is_P[:, max(0, lay.K - k):].numel()
    return top, tot


if __name__ == "__main__":
    f, d = FlightConfig(), MTJConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run the error-model self-test and exit")
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--model", default="gcnet_refined2.pt")
    ap.add_argument("--out", default="rq3")
    ap.add_argument("--n", type=int, default=100, help="held-out flights per chip")
    ap.add_argument("--chips", type=int, default=3)
    ap.add_argument("--chip-offset", type=int, default=0)
    ap.add_argument("--state-map", nargs="+", default=["1=P"], help="1=P | 1=AP")
    ap.add_argument("--twin", action="store_true", help="also fly the matched symmetric twin of each chip")
    ap.add_argument("--set", nargs="*", default=[], help="MTJConfig overrides, key=value")
    ap.add_argument("--open-loop-states", type=int, default=4000)
    ap.add_argument("--cal-states", type=int, default=8000)
    ap.add_argument("--dt", type=float, default=f.dt)
    ap.add_argument("--mode", default="zoh", choices=["zoh", "continuous"])
    ap.add_argument("--control-dt", type=float, default=f.control_dt)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--margin", type=float, default=None, help="fly the T x k time-margin task "
                    "(MarginNet(g=this), e.g. 0.8829 with --run big_m110 --model gcnet_m110_hw_w8.pt)")
    ap.add_argument("--tol-km", type=float, default=300_000.0,
                    help="per-flight success tolerance (frozen 13 Dec: 300,000 km)")
    for flag, field, typ in GRID:
        ap.add_argument("--" + flag, type=typ, nargs="+", default=[getattr(d, field)])
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.threads:
        torch.set_num_threads(a.threads)

    base_cfg = dataclasses.replace(d, wer_model="gapE", **parse_set(a.set, d))
    dev = torch.device("cpu")
    is_m = a.margin is not None
    net, net_path = load_net(a.run, a.model, dev, a.margin)
    rd = run_dir(a.run)
    tr, ev = np.load(os.path.join(rd, "data_train.npz")), np.load(os.path.join(rd, "data_eval.npz"))
    g = np.random.default_rng(0)
    S_tr = tr["states"].reshape(-1, 6)
    X = torch.as_tensor(S_tr[g.choice(len(S_tr), min(a.cal_states, len(S_tr)), replace=False)]).float()
    S_ev = ev["states"].reshape(-1, 6)
    D_ev = (ev["u"].reshape(-1, 3) / float(ev["g"])) if is_m else ev["dirs"].reshape(-1, 3)
    idx = g.choice(len(S_ev), min(a.open_loop_states, len(S_ev)), replace=False)
    Xe, De = torch.as_tensor(S_ev[idx]).float(), torch.as_tensor(D_ev[idx]).float()
    n = min(a.n, len(ev["T64"]))
    x0 = torch.as_tensor(ev["x_start"][:n]).float()
    T = torch.as_tensor(ev["T64"][:n]).float()

    od = os.path.join(rd, "mtj_sweep"); os.makedirs(od, exist_ok=True)
    csv_path = os.path.join(od, a.out + ".csv")
    with open(os.path.join(od, a.out + ".json"), "w") as fh:
        json.dump({**vars(a), "model_path": net_path, "base_cfg": dataclasses.asdict(base_cfg)}, fh, indent=2)

    keys = [field for _, field, _ in GRID] + ["state_map"]
    cols = (["model", "arm"] + keys + ["chip", "realised_flip_rate", "fail_PA", "fail_AP", "backhop_fail",
            "w_mean_shift", "w_rms_shift", "rd_flipped", "ol_err_vs_float_mean", "ol_err_vs_expert_mean",
            "pos_km_mean", "pos_km_median", "pos_km_p95", "tol_km", "pct_arrived", "protect_cells",
            "protect_frac", "vel_ms_median", "diverged", "seconds"])
    done = set()
    if os.path.isfile(csv_path):
        with open(csv_path) as fh:
            for r in csv.DictReader(fh):
                done.add(tuple(r[k] for k in ["model", "arm"] + keys + ["chip"]))
    fh = open(csv_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=cols)
    if not done:
        w.writeheader()

    with torch.no_grad():
        y_float = net.direction(Xe) if is_m else net(Xe)
    combos = list(itertools.product(*[getattr(a, fl.replace("-", "_")) for fl, _, _ in GRID], a.state_map))
    arms = ["asym", "sym"] if a.twin else ["asym"]
    print(f"[rq3] {len(combos)} settings x {len(arms)} arms x {a.chips} chips x {n} flights -> {csv_path}")
    for ci, combo in enumerate(combos):
        setting = dict(zip(keys, combo))
        cfg_a = dataclasses.replace(base_cfg, **{k: setting[k] for k in keys[:-1]})
        for chip in range(a.chip_offset, a.chip_offset + a.chips):
            for arm in arms:
                cfg = cfg_a if arm == "asym" else symmetric_twin(cfg_a)
                row = {"model": a.model, "arm": arm, **setting, "chip": chip}
                if tuple(str(row[k]) for k in ["model", "arm"] + keys + ["chip"]) in done:
                    continue
                t0 = time.time()
                torch.manual_seed(chip)
                m = MTJGCNet(net, cfg, X, chip_seed=chip, state_map=setting["state_map"])
                rdist = ReadDisturb(m, cfg, seed=chip)
                with torch.no_grad():
                    if is_m:                        # read 1: the freshly programmed chip
                        y = net.head(m.raw(Xe)); y = y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        rdist.reset()
                        res = R.fly_tv(R.raw_policy(m, net), x0, T, dt=a.dt, control_dt=a.control_dt)
                    else:
                        y = m(Xe)
                        rdist.reset()
                        res = fly(m, x0, T, dt=a.dt, mode=a.mode, control_dt=a.control_dt)
                p, v = res["pos_err_km"], res["vel_err_ms"]
                ok = torch.isfinite(p)
                q = lambda t, s: float(t[ok].quantile(s)) if ok.any() else float("nan")
                st, ws = m.stats(), weight_shift_report(m)
                n_prot, n_all = protect_cost(m, int(setting["protect_top_slices"]))
                fs = [l.flip_stats for l in m.layers]
                row.update(realised_flip_rate=st["realised_flip_rate"],
                           fail_PA=sum(s.get("fail_PA", 0) for s in fs), fail_AP=sum(s.get("fail_AP", 0) for s in fs),
                           backhop_fail=sum(s.get("backhop_fail", 0) for s in fs),
                           w_mean_shift=float(np.mean([r["mean_shift"] for r in ws])),
                           w_rms_shift=float(np.mean([r["rms_shift"] for r in ws])),
                           rd_flipped=rdist.stats()["flipped"],
                           ol_err_vs_float_mean=float(cos_err(y_float, y).mean()),
                           ol_err_vs_expert_mean=float(cos_err(y, De).mean()),
                           pos_km_mean=float(p[ok].mean()) if ok.any() else float("nan"),
                           pos_km_median=q(p, .5), pos_km_p95=q(p, .95),
                           tol_km=a.tol_km,
                           pct_arrived=float((p[ok] < a.tol_km).float().mean()) if ok.any() else float("nan"),
                           protect_cells=n_prot, protect_frac=(n_prot / n_all) if n_all else 0.0,
                           vel_ms_median=q(v, .5),
                           diverged=int((~ok).sum()), seconds=time.time() - t0)
                rdist.remove()
                w.writerow(row); fh.flush()
                print(f"[{ci + 1}/{len(combos)}] {arm:4s} chip {chip} " +
                      " ".join(f"{k}={setting[k]}" for k in keys) +
                      f": flips {row['realised_flip_rate']:.2e} (PA {row['fail_PA']}, AP {row['fail_AP']}), "
                      f"mean dW {row['w_mean_shift']:+.2f}, miss median {row['pos_km_median']:.4g} km, "
                      f"arrived {100 * row['pct_arrived']:.0f}% < {a.tol_km:,.0f} km [{row['seconds']:.0f}s]")
    fh.close()
    print("[rq3] done:", csv_path)
