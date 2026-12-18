"""RQ4 on calibrated chips: does a chip calibrated at 25 C still fly when it warms up?

For each chip: build an 8-bit margin chip with device spread, judge it, run the per-chip fine-tune
(27_chip_finetune.py's recipe) at 25 C, then heat the programmed chip to each --temps value and
judge again. Heating follows mtj.py's model: R_P stays fixed, TMR(T) falls linearly to
tmr_scale_at_125c x TMR at 125 C, so every AP cell's conductance rises by
(1 + TMR(25)) / (1 + TMR(T)) while its fixed spread draw is kept.

Arms at each temperature:
  hot   - chip decoded with the 25 C conductance step (what a chip does if nobody corrects it)
  comp  - decoder uses the conductance step at the actual temperature (a temperature sensor plus
          one digital gain per layer; no re-calibration of the cells)
--cal-temp T calibrates with the chip at T (per-temperature-band calibration); 'hot' then means
the T-step decoder. Scored at the frozen gate (< 300,000 km per flight, % of flights arriving).

    python scripts/33_calib_temp.py --net runs/big_m110/gcnet_m110_hw_w8.pt --data big_m110 \
        --sigma 0.005 --chips 12 13 14 15 --temps 25 50 75 100 125 --threads 4 \
        --out runs/big_m110/mtj_sweep/cloud_m110_calib_temp.csv
"""
import argparse, csv, dataclasses, os, time
import numpy as np
import torch

from _common import CODE, run_dir
from gcnet.config import MTJConfig
from gcnet import robust as R, immunity as I
from gcnet.margin import MarginNet
from gcnet.model import GCNet
from gcnet.mtj import tmr_at


@torch.no_grad()
def set_temperature(chip, temp_c, compensate):
    """Move every crossbar layer of a programmed chip to temp_c (from whatever it is at now)."""
    for lay in chip.layers:
        if not hasattr(lay, "Gc"):
            continue                                   # digital layer
        if not hasattr(lay, "_tmr25"):
            lay._tmr25 = float(lay.tmr_T); lay._dGref = float(lay.dG_nom)
        new = tmr_at(dataclasses.replace(lay.cfg, temp_c=float(temp_c)))
        f = (1.0 + lay.tmr_T) / (1.0 + new)           # AP conductance factor relative to now
        isP = lay.is_P
        if lay.pad:
            isP = torch.nn.functional.pad(isP, (0, 0, 0, lay.pad), value=True)
        lay.Gc = torch.where(isP, lay.Gc, lay.Gc * f).contiguous()
        if lay.cfg.encoding == "reference":            # reference column cells drift too
            rP = lay.ref_is_P
            if lay.pad:
                rP = torch.nn.functional.pad(rP, (0, 0, 0, lay.pad), value=True)
            lay.Gref = torch.where(rP, lay.Gref, lay.Gref * f)
        lay.tmr_T = new
        lay._Gm = None
        lay.dG_nom = (lay.gP_nom - 1.0 / (lay.r_p * (1.0 + new))) if compensate else lay._dGref


def freeze_reference(chip):
    """The decoder's step from now on = the step at the current temperature (after calibrating there)."""
    for lay in chip.layers:
        if hasattr(lay, "Gc"):
            lay._dGref = float(lay.dG_nom)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True); ap.add_argument("--data", default="big_m110")
    ap.add_argument("--sigma", type=float, default=0.005)
    ap.add_argument("--chips", type=int, nargs="+", default=[12])
    ap.add_argument("--temps", type=float, nargs="+", default=[25, 50, 75, 100, 125])
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--eval-offset", type=int, default=500)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--read-noise", type=float, default=0.0,
                    help="per-read noise at judging time (e.g. 0.0005 = 0.5%% averaged over 100 reads)")
    ap.add_argument("--cal-temp", type=float, default=25.0,
                    help="calibrate (measure cells + fine-tune) with the chip at this temperature")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(os.path.join(CODE, a.net), map_location="cpu")
    net = MarginNet(g=float(ck["state_dict"]["g"])) if ck.get("kind") == "MarginNet" else GCNet()
    net.load_state_dict(ck["state_dict"]); net.eval()
    ev = np.load(os.path.join(run_dir(a.data), "data_eval.npz"))
    sl = slice(a.eval_offset, a.eval_offset + a.n)
    X = torch.as_tensor(ev["x_start"][sl], dtype=torch.float32); T = torch.as_tensor(ev["T64"][sl], dtype=torch.float32)
    tr = np.load(os.path.join(run_dir(a.data), "data_train.npz"))
    S = tr["states"].reshape(-1, 6)
    x_cal = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()
    n = int(tr["n_narrow"]) if "n_narrow" in tr else len(tr["T64"]) // 2
    Xtr = torch.as_tensor(tr["x_start"][:n], dtype=torch.float32); Ttr = torch.as_tensor(tr["T64"][:n], dtype=torch.float32)
    outp = os.path.join(CODE, a.out); os.makedirs(os.path.dirname(outp), exist_ok=True)
    new = not os.path.exists(outp)
    f = open(outp, "a", newline=""); w = csv.writer(f)
    if new:
        w.writerow(["net", "sigma", "read_noise", "cal_temp", "chip", "stage", "temp_c", "arm", "tmr_at_temp", "n", "median_km",
                    "pct_arrived", "pct_under_710k", "vel_median_ms", "finetune_seconds"])
    name = os.path.basename(a.net)
    for c in a.chips:
        cfg = dataclasses.replace(MTJConfig(), weight_bits=8, tmr=1.5, device_sigma=a.sigma, read_noise=0.0,
                                  dac_bits=None, adc_bits=None, temp_c=25.0)
        chip = I.build_chip(net, cfg, x_cal, seed=c)

        def judge(stage, secs):
            for lay in chip.layers:
                if hasattr(lay, "Gc"):
                    lay.cfg = dataclasses.replace(lay.cfg, read_noise=a.read_noise)
            for t in a.temps:
                for arm in (["hot", "comp"] if t != a.cal_temp else ["hot"]):
                    set_temperature(chip, t, arm == "comp")
                    with torch.no_grad():
                        s = R.stats(R.fly_tv(R.raw_policy(chip, net), X, T))
                    w.writerow([name, a.sigma, a.read_noise, a.cal_temp, c, stage, t, arm, tmr_at(dataclasses.replace(cfg, temp_c=t)), s["n"],
                                s["median_km"], s["pct_arrived"], s["pct_under_710k"], s["vel_median_ms"], secs]); f.flush()
                    print(f"chip {c} {stage:6s} {t:5.0f} C {arm:4s}: median {s['median_km']:.4g} km, "
                          f"{s['pct_arrived']:.0f}% < 300k", flush=True)
            set_temperature(chip, a.cal_temp, False)
            for lay in chip.layers:
                if hasattr(lay, "Gc"):
                    lay.cfg = dataclasses.replace(lay.cfg, read_noise=0.0)

        set_temperature(chip, a.cal_temp, True); freeze_reference(chip)
        judge("before", 0)
        t0 = time.time()
        chip = I.chip_finetune(chip, net, Xtr, Ttr, iters=a.iters, lr=a.lr, batch=a.batch, seed=c, log=None,
                               exact=True)
        judge("after", round(time.time() - t0))
    f.close()
