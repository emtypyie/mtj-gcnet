"""Export a simulated MTJ chip as a resistance map (what a physical crossbar would hold).

Builds the chip the paper uses (8-bit weights, differential sign-magnitude encoding with 7 magnitude
slices, 1 bit per cell, state map 1 = P, R_P = 6 kOhm, TMR 150 %, ideal DAC/ADC) from the seed-0
time-margin chip-aware net, in two versions:

  ideal       no device spread, every cell at exactly R_P or R_P (1 + TMR)
  calibrated  0.5 % log-normal cell spread, then the per-chip calibration of 27_chip_finetune.py
              (same settings as the paper: --iters 300 --lr 1e-5 --batch 64 --exact)

For every crossbar layer it writes (docs/resistance-map/<chip>/):
  layer<L>.npz        R_ohm (in, out, slice, sign) float64, state_P (same shape, True = P),
                      q_int (out, in) 8-bit integer weight the cells store, s_w (out,) digital
                      scale per output column, bias (out,), x_scale / dac_unsigned (DAC step)
  layer<L>_R_ohm.csv  rows = inputs, columns = o<out>_b<slice>_<pos|neg>, resistance in ohms
  layer<L>_qint.csv   rows = outputs, columns = inputs, the integer weight
and summary.json / summary.md with R_P / R_AP statistics, cells per state, and for the calibrated
chip the cells whose state differs from the ideal chip.

Check: for each layer, the output is recomputed in numpy from the saved resistances only
(y = s_w * sum_k 2^k (x . (G+ - G-)) / dG + bias, with dG = 1/R_P - 1/R_AP nominal) and compared
with the simulator's layer output on 2,000 calibration states; the calibrated chip is also flown
on 100 held-out starts with and without 0.05 % read noise.

Run from code/:
    python scripts/45_export_resistances.py                    # both chips (calibration ~1 h, CPU)
    python scripts/45_export_resistances.py --skip-calibrated  # ideal chip only (seconds)
"""
import argparse, dataclasses, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from _common import CODE, run_dir
from gcnet.config import MTJConfig
from gcnet import robust as R, immunity as I
from gcnet.model import GCNet
from gcnet.margin import MarginNet

SIGN = ("pos", "neg")


def layer_arrays(lay):
    """Resistances, states and integer codes of one MTJLinear, padding rows dropped."""
    Gc = lay.Gc[:, :, :lay.in_f, :].double()                      # (2, K, in, out)
    isP = lay.is_P[:, :, :lay.in_f, :].bool()
    R_ohm = (1.0 / Gc).permute(2, 3, 1, 0).numpy()                # (in, out, K, 2)
    st = isP.permute(2, 3, 1, 0).numpy()
    w2 = (2 ** torch.arange(lay.K)).view(lay.K, 1, 1)
    q = ((isP[0].long() - isP[1].long()) * w2).sum(0).t().numpy()  # (out, in)
    return R_ohm, st, q


def save_layer(d, L, lay):
    R_ohm, st, q = layer_arrays(lay)
    n_in, n_out, K, _ = R_ohm.shape
    np.savez_compressed(os.path.join(d, f"layer{L}.npz"), R_ohm=R_ohm, state_P=st, q_int=q,
                        s_w=lay.s_w.view(-1).double().numpy(), bias=lay.bias.double().numpy(),
                        x_scale=np.nan if lay.x_scale is None else lay.x_scale,
                        dac_unsigned=lay.dac_unsigned, r_p_nominal=lay.r_p,
                        tmr_nominal=lay.gP_nom / lay.gAP_nom - 1.0)
    cols = [f"o{o}_b{k}_{SIGN[s]}" for o in range(n_out) for k in range(K) for s in range(2)]
    np.savetxt(os.path.join(d, f"layer{L}_R_ohm.csv"), R_ohm.reshape(n_in, -1), delimiter=",",
               fmt="%.3f", header=",".join(cols), comments="")
    np.savetxt(os.path.join(d, f"layer{L}_qint.csv"), q, delimiter=",", fmt="%d",
               header=",".join(f"in{i}" for i in range(n_in)), comments="")
    return R_ohm, st, q


def numpy_layer(path, x, r_p, tmr):
    """Layer output recomputed from the saved file only (ideal DAC/ADC, no read noise)."""
    z = np.load(path)
    G = 1.0 / z["R_ohm"]                                          # (in, out, K, 2)
    dG = 1.0 / r_p - 1.0 / (r_p * (1.0 + tmr))
    K = G.shape[2]
    w_eff = ((G[..., 0] - G[..., 1]) * (2.0 ** np.arange(K))).sum(-1) / dG   # (in, out), integer units
    return (x @ w_eff) * z["s_w"] + z["bias"]


def summary(chip_name, arrs, ref_states=None):
    out = {"chip": chip_name, "layers": []}
    allP, allAP, nP, nAP, nflip, ncells = [], [], 0, 0, 0, 0
    for L, (R_ohm, st, q) in enumerate(arrs):
        rP, rAP = R_ohm[st], R_ohm[~st]
        d = {"layer": L, "shape_in_out_slice_sign": list(R_ohm.shape), "cells": int(st.size),
             "cells_P": int(st.sum()), "cells_AP": int((~st).sum())}
        for nm, r in (("R_P", rP), ("R_AP", rAP)):
            d[nm] = {"min": float(r.min()), "max": float(r.max()), "mean": float(r.mean()), "std": float(r.std())}
        if ref_states is not None:
            fl = int((st != ref_states[L]).sum())
            d["cells_changed_vs_ideal"] = fl
            d["weights_changed_vs_ideal"] = int((q != ref_states[L + 100]).sum())
            nflip += fl
        out["layers"].append(d)
        allP.append(rP); allAP.append(rAP); nP += d["cells_P"]; nAP += d["cells_AP"]; ncells += d["cells"]
        allP_, allAP_ = np.concatenate(allP), np.concatenate(allAP)
    out["total"] = {"cells": ncells, "cells_P": nP, "cells_AP": nAP,
                    "R_P": {"min": float(allP_.min()), "max": float(allP_.max()), "mean": float(allP_.mean()), "std": float(allP_.std())},
                    "R_AP": {"min": float(allAP_.min()), "max": float(allAP_.max()), "mean": float(allAP_.mean()), "std": float(allAP_.std())}}
    if ref_states is not None:
        out["total"]["cells_changed_vs_ideal"] = nflip
    return out


def check(chip, d, x_cal, r_p, tmr):
    """Max relative error between the simulator's layer outputs and the numpy rebuild."""
    res = []
    h = (x_cal - chip.x_mean) / chip.x_std
    with torch.no_grad():
        for L, lay in enumerate(chip.layers):
            y_sim = lay(h).double().numpy()
            y_np = numpy_layer(os.path.join(d, f"layer{L}.npz"), h.double().numpy(), r_p, tmr)
            err = np.abs(y_sim - y_np).max() / max(np.abs(y_sim).max(), 1e-30)
            res.append(float(err))
            h = F.softplus(lay(h)) if L < len(chip.layers) - 1 else h
    return res


def fly(chip, net, X, T, rn):
    for lay in chip.layers:
        lay.cfg = dataclasses.replace(lay.cfg, read_noise=rn)
    with torch.no_grad():
        s = R.stats(R.fly_tv(R.raw_policy(chip, net), X, T))
    for lay in chip.layers:
        lay.cfg = dataclasses.replace(lay.cfg, read_noise=0.0)
    return {"read_noise": rn, "n": s["n"], "median_km": s["median_km"], "pct_arrived": s["pct_arrived"]}


def write_md(path, summ, extra):
    lines = [f"# Resistance map summary: {summ['chip']}", ""]
    for k, v in extra.items():
        lines.append(f"- {k}: {v}")
    lines += ["", "| Layer | in x out x slices x 2 | cells | P | AP | R_P min / mean / max / std (ohm) | R_AP min / mean / max / std (ohm) |"
              + (" changed vs ideal (cells / weights) |" if "cells_changed_vs_ideal" in summ["layers"][0] else ""),
              "|---|---|---|---|---|---|---|" + ("---|" if "cells_changed_vs_ideal" in summ["layers"][0] else "")]
    f = lambda r: f"{r['min']:.0f} / {r['mean']:.1f} / {r['max']:.0f} / {r['std']:.1f}"
    for d in summ["layers"]:
        row = f"| {d['layer']} | {' x '.join(map(str, d['shape_in_out_slice_sign']))} | {d['cells']} | {d['cells_P']} | {d['cells_AP']} | {f(d['R_P'])} | {f(d['R_AP'])} |"
        if "cells_changed_vs_ideal" in d:
            row += f" {d['cells_changed_vs_ideal']} / {d['weights_changed_vs_ideal']} |"
        lines.append(row)
    t = summ["total"]
    lines += ["", f"Total: {t['cells']} cells, {t['cells_P']} P, {t['cells_AP']} AP. "
              f"R_P {f(t['R_P'])}; R_AP {f(t['R_AP'])}."]
    if "cells_changed_vs_ideal" in t:
        lines.append(f"Cells whose state differs from the ideal chip: {t['cells_changed_vs_ideal']}.")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="checkpoints/gcnet_m110_hw_w8.pt")
    ap.add_argument("--data", default="big_m110")
    ap.add_argument("--sigma", type=float, default=0.005)
    ap.add_argument("--chip", type=int, default=1, help="chip seed of the calibrated chip")
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--eval-offset", type=int, default=500)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join("..", "docs", "resistance-map"))
    ap.add_argument("--skip-calibrated", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(os.path.join(CODE, a.net), map_location="cpu")
    net = MarginNet(g=float(ck["state_dict"]["g"])) if ck.get("kind") == "MarginNet" else GCNet()
    net.load_state_dict(ck["state_dict"]); net.eval()
    ev = np.load(os.path.join(run_dir(a.data), "data_eval.npz"))
    X = torch.as_tensor(ev["x_start"][a.eval_offset:a.eval_offset + a.n], dtype=torch.float32)
    T = torch.as_tensor(ev["T64"][a.eval_offset:a.eval_offset + a.n], dtype=torch.float32)
    tr = np.load(os.path.join(run_dir(a.data), "data_train.npz"))
    S = tr["states"].reshape(-1, 6)
    x_cal = torch.as_tensor(S[np.random.default_rng(0).choice(len(S), 8000, replace=False)]).float()
    n = int(tr["n_narrow"]) if "n_narrow" in tr else len(tr["T64"]) // 2
    Xtr = torch.as_tensor(tr["x_start"][:n], dtype=torch.float32); Ttr = torch.as_tensor(tr["T64"][:n], dtype=torch.float32)
    out_root = os.path.normpath(os.path.join(CODE, a.out))
    base = dataclasses.replace(MTJConfig(), weight_bits=8, tmr=1.5, read_noise=0.0, dac_bits=None, adc_bits=None)
    r_p, tmr = base.r_p_ohm, base.tmr
    x_chk = x_cal[:2000]
    common = {"net": a.net, "weight_bits": 8, "encoding": base.encoding, "R_P_nominal_ohm": r_p,
              "TMR_nominal": tmr, "R_AP_nominal_ohm": r_p * (1 + tmr), "dac_bits": "ideal", "adc_bits": "ideal"}

    # ---- ideal chip ---------------------------------------------------------------------------
    chip0 = I.build_chip(net, dataclasses.replace(base, device_sigma=0.0), x_cal, seed=a.chip)
    d0 = os.path.join(out_root, "ideal_chip"); os.makedirs(d0, exist_ok=True)
    arrs0 = [save_layer(d0, L, lay) for L, lay in enumerate(chip0.layers)]
    s0 = summary("ideal 8-bit chip (no spread)", arrs0)
    s0.update(common, device_sigma=0.0, check_max_rel_err_per_layer=check(chip0, d0, x_chk, r_p, tmr),
              flights=[fly(chip0, net, X, T, 0.0)])
    json.dump(s0, open(os.path.join(d0, "summary.json"), "w"), indent=2)
    write_md(os.path.join(d0, "summary.md"), s0, {"net": a.net, "device spread": "0",
             "numpy rebuild vs simulator, max rel. error per layer": s0["check_max_rel_err_per_layer"],
             "flights": s0["flights"]})
    print("ideal chip:", s0["check_max_rel_err_per_layer"], s0["flights"], flush=True)

    # ---- calibrated chip ----------------------------------------------------------------------
    if not a.skip_calibrated:
        cfg = dataclasses.replace(base, device_sigma=a.sigma)
        chip = I.build_chip(net, cfg, x_cal, seed=a.chip)
        before = fly(chip, net, X, T, 0.0)
        print("spread chip before calibration:", before, flush=True)
        t0 = time.time()
        chip = I.chip_finetune(chip, net, Xtr, Ttr, iters=a.iters, lr=a.lr, batch=a.batch, seed=a.chip,
                               log=print, exact=True)
        secs = round(time.time() - t0)
        d1 = os.path.join(out_root, f"calibrated_chip_sigma{a.sigma:g}_chip{a.chip}"); os.makedirs(d1, exist_ok=True)
        arrs1 = [save_layer(d1, L, lay) for L, lay in enumerate(chip.layers)]
        ref = {L: arrs0[L][1] for L in range(len(arrs0))}
        ref.update({L + 100: arrs0[L][2] for L in range(len(arrs0))})
        s1 = summary(f"calibrated chip, {a.sigma * 100:g}% spread, chip seed {a.chip}", arrs1, ref)
        s1.update(common, device_sigma=a.sigma, chip_seed=a.chip, calibration={"iters": a.iters, "lr": a.lr,
                  "batch": a.batch, "exact": True, "seconds": secs},
                  check_max_rel_err_per_layer=check(chip, d1, x_chk, r_p, tmr),
                  flights_before_calibration=before,
                  flights=[fly(chip, net, X, T, 0.0), fly(chip, net, X, T, 0.0005)])
        json.dump(s1, open(os.path.join(d1, "summary.json"), "w"), indent=2)
        write_md(os.path.join(d1, "summary.md"), s1, {"net": a.net, "device spread": f"{a.sigma * 100:g}% (log-normal)",
                 "chip seed": a.chip, "calibration": s1["calibration"],
                 "numpy rebuild vs simulator, max rel. error per layer": s1["check_max_rel_err_per_layer"],
                 "flights before calibration": before, "flights after calibration": s1["flights"]})
        print("calibrated chip:", s1["check_max_rel_err_per_layer"], s1["flights"], flush=True)
