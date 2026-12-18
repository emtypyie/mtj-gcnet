"""Noise-immunity pilot, route 1b: per-chip fine-tune (gcnet/immunity.py chip_finetune).
A spacecraft carries ONE chip, so a one-off ground calibration per chip is affordable: program the
chip, measure every cell in both states, refine the weights against THIS chip's effective weights
(straight-through), re-program the final codes, then fly. Read noise (fresh every read) cannot be
calibrated away, so the chip is judged with and without it.

    python scripts/27_chip_finetune.py --net runs/cloud_margin/k1.10/thr_q8.pt --sigma 0.01 --chips 0 1 2 \
        --iters 300 --lr 1e-5 --out runs/cloud_immunity/finetune.csv
"""
import argparse, csv, dataclasses, os, time
import numpy as np
import torch
from _common import CODE, run_dir
from gcnet.config import MTJConfig
from gcnet import robust as R, immunity as I
from gcnet.model import GCNet
from gcnet.margin import MarginNet

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True); ap.add_argument("--name", default=None)
    ap.add_argument("--data", default="cloud_margin/k1.10")
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--eval-read-noise", type=float, nargs="+", default=[0.0, 0.005])
    ap.add_argument("--dac", default="none"); ap.add_argument("--adc", default="none")
    ap.add_argument("--chips", type=int, nargs="+", default=[0])
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--meas-noise", type=float, default=0.0)
    ap.add_argument("--lr-end", type=float, default=None, help="cosine decay to this lr")
    ap.add_argument("--exact", action="store_true", help="forward through the full simulator (DAC/ADC) during the fine-tune")
    ap.add_argument("--eval-n-reads", type=int, nargs="+", default=[1], help="read averaging at judging time")
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--eval-offset", type=int, default=0, help="skip this many eval starts (e.g. 500 to score past the val slice)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-chip", default=None, help="save each calibrated chip to this prefix (+ _chip<c>.pt)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(os.path.join(CODE, a.net), map_location="cpu")
    net = MarginNet(g=float(ck["state_dict"]["g"])) if ck.get("kind") == "MarginNet" else GCNet()
    net.load_state_dict(ck["state_dict"]); net.eval()
    name = a.name or os.path.basename(a.net)
    ev = np.load(os.path.join(run_dir(a.data), "data_eval.npz"))
    X = torch.as_tensor(ev["x_start"][a.eval_offset:a.eval_offset + a.n], dtype=torch.float32); T = torch.as_tensor(ev["T64"][a.eval_offset:a.eval_offset + a.n], dtype=torch.float32)
    tr = np.load(os.path.join(run_dir(a.data), "data_train.npz"))
    S = tr["states"].reshape(-1, 6)
    x_cal = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()
    n = int(tr["n_narrow"]) if "n_narrow" in tr else len(tr["T64"]) // 2
    Xtr = torch.as_tensor(tr["x_start"][:n], dtype=torch.float32); Ttr = torch.as_tensor(tr["T64"][:n], dtype=torch.float32)
    outp = os.path.join(CODE, a.out); os.makedirs(os.path.dirname(outp), exist_ok=True)
    new = not os.path.exists(outp)
    f = open(outp, "a", newline=""); w = csv.writer(f)
    if new:
        w.writerow(["net", "sigma", "dac", "adc", "meas_noise", "iters", "lr", "lr_end", "exact", "chip", "stage", "read_noise", "n",
                    "n_reads", "median_km", "pct_arrived", "pct_under_710k", "vel_median_ms", "finetune_seconds"])
    dac = None if a.dac == "none" else int(a.dac); adc = None if a.adc == "none" else int(a.adc)
    for c in a.chips:
        cfg = dataclasses.replace(MTJConfig(), weight_bits=8, tmr=1.5, device_sigma=a.sigma, read_noise=0.0,
                                  dac_bits=dac, adc_bits=adc)
        chip = I.build_chip(net, cfg, x_cal, seed=c)
        def judge(stage, secs):
            for rn, nr in [(rn, nr) for rn in a.eval_read_noise for nr in a.eval_n_reads if rn > 0 or nr == 1]:
                for lay in chip.layers:
                    lay.cfg = dataclasses.replace(lay.cfg, read_noise=rn); lay.n_reads = nr
                with torch.no_grad():
                    s = R.stats(R.fly_tv(R.raw_policy(chip, net), X, T))
                w.writerow([name, a.sigma, a.dac, a.adc, a.meas_noise, a.iters, a.lr, a.lr_end, a.exact, c, stage, rn, s["n"], nr, s["median_km"],
                            s["pct_arrived"], s["pct_under_710k"], s["vel_median_ms"], secs]); f.flush()
                print(f"{name} sigma {a.sigma} chip {c} {stage:9s} rn {rn} reads {nr}: median {s['median_km']:.4g} km, "
                      f"{s['pct_arrived']:.0f}% < 300k, {s['pct_under_710k']:.0f}% < 710k", flush=True)
            for lay in chip.layers:
                lay.cfg = dataclasses.replace(lay.cfg, read_noise=0.0); lay.n_reads = 1
        judge("before", 0)
        t0 = time.time()
        chip = I.chip_finetune(chip, net, Xtr, Ttr, iters=a.iters, lr=a.lr, batch=a.batch, meas_noise=a.meas_noise,
                               seed=c, log=print, lr_end=a.lr_end, exact=a.exact)
        judge("after", round(time.time() - t0))
        if a.save_chip:
            torch.save({"chip": chip, "net_path": a.net, "sigma": a.sigma, "meas_noise": a.meas_noise, "chip_seed": c},
                       os.path.join(CODE, f"{a.save_chip}_chip{c}.pt"))
    f.close()
