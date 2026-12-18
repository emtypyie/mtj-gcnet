"""Robustness pilots, judging: fly each net closed-loop under weight noise, 8-bit weights and on
the MTJ chip simulator (gcnet/mtj.py). ZOH, dt 0.01, control_dt 0.05 (same as 04/14).

    python scripts/21_robust_eval.py --net ref=checkpoints/gcnet_big_refined2.pt@cloud_t100 \
        --net noise=runs/cloud_t100/flat_noise.pt@cloud_t100 --out runs/cloud_robust/flat.csv
Each --net is name=checkpoint@data_run; the eval starts come from runs/<data_run>/data_eval.npz
(cloud_t100 = the baseline/big eval seed) or runs/cloud_margin/k<k>/data_eval.npz for margin arms
(give the folder, e.g. @cloud_margin/k1.05). Calibration states for the chip come from the same
folder's data_train.npz.

Conditions (each a row in the CSV):
  clean            float net
  mult_<s>         multiplicative weight noise W(1+s z), one draw per flight
  lsb_<s>          additive weight noise s x (per-column 8-bit step), one draw per flight
  q8               8-bit per-column weights (= ideal 8-bit MTJ chip; checked against mtj.py)
  q8_lsb<s>        8-bit weights + s LSB random noise (spread-like error on top of rounding)
  chip_ideal8      mtj.py: 8-bit weights, TMR huge, no spread/noise, ideal DAC/ADC (sanity check)
  chip_mitig       mtj.py: TMR 150 %, spread 1 %, read noise 0.5 %, 8-bit weights, DAC 10, ADC 12
                   per-column range (the cheap-mitigation combo of docs/review/2026-12-12-mtj-mitigations.md)
  chip_spec        mtj.py: config.py MTJConfig defaults (TMR 150 %, spread 5 %, read 1 %, DAC 7, ADC 9)
Frozen task (13 Dec): success = per-flight final miss < --tol-km (default 300,000 km). We report the
median miss, the % of flights under the old 710k proposal and the % under --tol-km (pct_under_tol).
"""
import argparse, csv, dataclasses, os, sys, time
import numpy as np
import torch
from _common import CODE, run_dir
from gcnet.model import GCNet
from gcnet.margin import MarginNet
from gcnet.config import MTJConfig
from gcnet.mtj import MTJGCNet
from gcnet import robust as R


def load(path):
    p = path if os.path.isabs(path) else os.path.join(CODE, path)
    ck = torch.load(p, map_location="cpu")
    m = MarginNet(g=float(ck["state_dict"]["g"])) if ck.get("kind") == "MarginNet" else GCNet()
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", action="append", required=True)
    ap.add_argument("--n", type=int, default=500, help="flights for float/noise conditions")
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--n-chip", type=int, default=100)
    ap.add_argument("--mult", type=float, nargs="*", default=[1e-4, 3e-4, 1e-3])
    ap.add_argument("--lsb", type=float, nargs="*", default=[0.25, 0.5, 1.0])
    ap.add_argument("--q8-lsb", type=float, nargs="*", default=[0.1, 0.25, 1.0])
    ap.add_argument("--skip-spec", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tol-km", type=float, default=300000.0, help="frozen success tolerance: per-flight final miss < tol")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(os.path.dirname(os.path.join(CODE, a.out)), exist_ok=True)
    rows = []
    f = open(os.path.join(CODE, a.out), "w", newline="")
    w = None
    for spec in a.net:
        name, rest = spec.split("=", 1)
        ck, drun = rest.split("@")
        net = load(ck)
        ev = np.load(os.path.join(run_dir(drun), "data_eval.npz"))
        X = torch.as_tensor(ev["x_start"][:a.n], dtype=torch.float32)
        T = torch.as_tensor(ev["T64"][:a.n], dtype=torch.float32)
        tr = np.load(os.path.join(run_dir(drun), "data_train.npz"))
        S = tr["states"].reshape(-1, 6)
        x_cal = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()

        def emit(cond, res, extra=None):
            global w
            s = R.stats(res)
            s["pct_under_tol"] = R.stats(res, a.tol_km)["pct_under_710k"]
            s.update(net=name, cond=cond, **(extra or {}))
            print(f"{name:12s} {cond:12s} median {s['median_km']:.4g} km  <710k {s['pct_under_710k']:.1f}%  "
                  f"<{a.tol_km/1e3:.0f}k {s['pct_under_tol']:.1f}%  "
                  f"vel {s['vel_median_ms']:.3g} m/s  (n {s['n']})", flush=True)
            if w is None:
                w = csv.DictWriter(f, fieldnames=["net", "cond", "n", "median_km", "mean_km", "p95_km",
                                                  "pct_under_710k", "pct_under_tol", "vel_median_ms", "chips"])
                w.writeheader()
            w.writerow({k: s.get(k, "") for k in w.fieldnames}); f.flush()

        with torch.no_grad():
            emit("clean", R.fly_tv(R.plain_policy(net), X, T))
            for s_ in a.mult:
                g = torch.Generator().manual_seed(7)
                emit(f"mult_{s_:g}", R.fly_tv(R.NoisyPolicy(net, len(X), s_, g, kind="mult"), X, T))
            for s_ in a.lsb:
                g = torch.Generator().manual_seed(7)
                emit(f"lsb_{s_:g}", R.fly_tv(R.NoisyPolicy(net, len(X), s_, g, kind="lsb"), X, T))
            q = R.fake_quant(net, 8)
            emit("q8", R.fly_tv(R.plain_policy(q), X, T))
            for s_ in a.q8_lsb:
                g = torch.Generator().manual_seed(7)
                emit(f"q8_lsb{s_:g}", R.fly_tv(R.NoisyPolicy(q, len(X), s_, g, kind="lsb"), X, T))
            chips = [("chip_ideal8", dict(tmr=1e6, device_sigma=0.0, read_noise=0.0, dac_bits=None, adc_bits=None,
                                          weight_bits=8), "layer", 1),
                     ("chip_mitig", dict(tmr=1.5, device_sigma=0.01, read_noise=0.005, dac_bits=10, adc_bits=12,
                                         weight_bits=8), "column", a.chips)]
            if not a.skip_spec:
                chips.append(("chip_spec", {}, "layer", a.chips))
            for cname, kw, rng_, nchips in chips:
                cfg = dataclasses.replace(MTJConfig(), **kw)
                res_all = {"pos_err_km": [], "vel_err_ms": []}
                calib = None
                for c in range(nchips):
                    chip = MTJGCNet(net, cfg, x_cal, chip_seed=c, calib=calib, adc_range=rng_)
                    calib = chip.calibration()
                    r = R.fly_tv(R.raw_policy(chip, net), X[:a.n_chip], T[:a.n_chip])
                    res_all["pos_err_km"].append(r["pos_err_km"]); res_all["vel_err_ms"].append(r["vel_err_ms"])
                emit(cname, {k: torch.cat(v) for k, v in res_all.items()}, dict(chips=nchips))
    f.close()
