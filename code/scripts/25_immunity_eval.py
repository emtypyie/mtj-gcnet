"""Noise-immunity pilots, judging (gcnet/immunity.py). Flies a net on programmed MTJ chips with
each fix applied, and scores at the FROZEN tolerance (per-flight miss < 300k km, chip = % arrived).

    python scripts/25_immunity_eval.py --net runs/cloud_margin/k1.10/thr_q8.pt --data cloud_margin/k1.10 \
        --fix none remap l2x2 l2x4 l2dig --sigma 0.01 0.02 --read-noise 0 0.005 --chips 5 --n 100 --out x.csv
Chip: 8-bit weights, TMR 150 %, DAC 10, ADC 12 with per-column range (win-4050's judging grid).
Fixes: none | remap (device-aware re-mapping, radius 3, exact measurement) | remap_m1 (1 % measurement
error) | l2x2 / l2x4 (layer 2 with 2 / 4 parallel cells per bit) | l2dig (layer 2 on a digital 8-bit MAC)
| remap+l2x2 | bias (per-chip closed-loop bias fine-tune, --bias-iters) | remap+bias
"""
import argparse, csv, dataclasses, os, time
import numpy as np
import torch
from _common import CODE, run_dir
from gcnet.config import MTJConfig
from gcnet import robust as R, immunity as I
from gcnet.model import GCNet
from gcnet.margin import MarginNet


def load(path):
    p = path if os.path.isabs(path) else os.path.join(CODE, path)
    ck = torch.load(p, map_location="cpu")
    m = MarginNet(g=float(ck["state_dict"]["g"])) if ck.get("kind") == "MarginNet" else GCNet()
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True); ap.add_argument("--name", default=None)
    ap.add_argument("--data", default="cloud_margin/k1.10")
    ap.add_argument("--fix", nargs="+", default=["none"])
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.01])
    ap.add_argument("--read-noise", type=float, nargs="+", default=[0.005])
    ap.add_argument("--chips", type=int, default=5); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dac", default="10"); ap.add_argument("--adc", default="12")
    ap.add_argument("--bias-iters", type=int, default=30)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    net = load(a.net); name = a.name or os.path.basename(a.net)
    ev = np.load(os.path.join(run_dir(a.data), "data_eval.npz"))
    X = torch.as_tensor(ev["x_start"][:a.n], dtype=torch.float32)
    T = torch.as_tensor(ev["T64"][:a.n], dtype=torch.float32)
    tr = np.load(os.path.join(run_dir(a.data), "data_train.npz"))
    S = tr["states"].reshape(-1, 6)
    x_cal = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()
    # training starts for the bias fine-tune: narrow bundle, disjoint from the eval set
    Xtr = torch.as_tensor(tr["x_start"][:2000], dtype=torch.float32); Ttr = torch.as_tensor(tr["T64"][:2000], dtype=torch.float32)
    outp = os.path.join(CODE, a.out); os.makedirs(os.path.dirname(outp), exist_ok=True)
    new = not os.path.exists(outp)
    f = open(outp, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["net", "dac", "adc", "fix", "sigma", "read_noise", "chip", "n", "median_km", "pct_arrived", "pct_under_710k",
                    "vel_median_ms", "remap_err_before_lsb", "remap_err_after_lsb", "seconds"])
    for sg in a.sigma:
        for rn in a.read_noise:
            cfg = dataclasses.replace(MTJConfig(), weight_bits=8, tmr=1.5, device_sigma=sg, read_noise=rn,
                                      dac_bits=None if a.dac == "none" else int(a.dac),
                                      adc_bits=None if a.adc == "none" else int(a.adc))
            for fix in a.fix:
                l2c = 2 if "l2x2" in fix else 4 if "l2x4" in fix else 1
                dig = (2,) if "l2dig" in fix else ()
                arr, med = [], []
                calib = None
                for c in range(a.chips):
                    t0 = time.time()
                    torch.manual_seed(c)
                    chip = I.build_chip(net, cfg, x_cal, seed=c, calib=calib, l2_cells=l2c, digital=dig)
                    if calib is None:
                        calib = chip.calibration()
                    eb = ea = ""
                    if "remap" in fix:
                        g = torch.Generator().manual_seed(500 + c)
                        r = I.remap(chip, net, radius=3, meas_noise=0.01 if "remap_m1" in fix else 0.0, gen=g,
                                    target_mode="float" if "remapf" in fix else "q")
                        eb = np.mean([x[1] for x in r]); ea = np.mean([x[2] for x in r])
                    if "bias" in fix:
                        pol = I.bias_tune(chip, net, Xtr, Ttr, iters=a.bias_iters, seed=c)
                    else:
                        pol = R.raw_policy(chip, net)
                    with torch.no_grad():
                        s = R.stats(R.fly_tv(pol, X, T))
                    w.writerow([name, a.dac, a.adc, fix, sg, rn, c, s["n"], s["median_km"], s["pct_arrived"], s["pct_under_710k"],
                                s["vel_median_ms"], eb, ea, round(time.time() - t0, 1)]); f.flush()
                    arr.append(s["pct_arrived"]); med.append(s["median_km"])
                print(f"{name:14s} dac {a.dac} adc {a.adc} {fix:12s} sigma {sg:<5g} rn {rn:<6g} arrived {np.mean(arr):5.1f}% "
                      f"(chips {', '.join(f'{x:.0f}' for x in arr)}) median {np.median(med):.4g} km", flush=True)
    f.close()
