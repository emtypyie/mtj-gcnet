"""Step 14 (week 6, RQ2-RQ4): fly the G&CNET closed-loop on simulated MTJ crossbar chips.

Every combination of the grid flags (each takes one or more values) is built on --chips chip
instances (different device spread / write-error / read-noise draws) and flown on the same
--n held-out starts. One CSV row per (setting, chip), written as it goes, so a long sweep can
be stopped and resumed (rows already in the CSV are skipped).

    python scripts/14_mtj_sweep.py --selftest                       # ideal chip == float net?
    python scripts/14_mtj_sweep.py --run big --tmr 0.5 0.7 1 1.5 2 --adc-bits 4 5 6 7 8 9 \\
        --chips 5 --n 100 --out rq2_tmr_adc                         # RQ2 main grid
    python scripts/14_mtj_sweep.py --wer 1e-3 1e-2 --wer-ratio 0.1 1 10 --out rq3_pilot
    python scripts/14_mtj_sweep.py --temp 25 75 125 --recalibrate 0 1 --out rq4_pilot

Columns: the settings, chip, realised write-flip rate, open-loop 1-cos vs the float net and vs
the expert directions (RQ1 link), closed-loop miss (km, m/s) mean/median/p95, diverged, seconds.
The first rows (chip = -1) are the float network itself on the same starts and states.
Flights use mode/control_dt the net was refined with (zoh, 0.05) and dt 0.01 by default.
Output: runs/<run>/mtj_sweep/<out>.csv (+ <out>.json with the arguments).
"""
import argparse, csv, dataclasses, itertools, json, os, time
import numpy as np
import torch
from _common import run_dir, CODE
from gcnet.config import MTJConfig, FlightConfig
from gcnet.model import GCNet
from gcnet.margin import MarginNet
from gcnet.mtj import MTJGCNet
from gcnet.closed_loop import fly
from gcnet import robust as R


def none_or(t):
    def f(s):
        return None if s.lower() in ("none", "ideal", "inf") else t(s)
    return f


def load_net(run, name, dev, margin=None):
    for p in (name, os.path.join(run_dir(run), name), os.path.join(CODE, "checkpoints", name)):
        if os.path.isfile(p):
            ck = torch.load(p, map_location=dev)
            m = (MarginNet(g=margin) if margin is not None else GCNet()).to(dev)
            m.load_state_dict(ck["state_dict"]); m.eval()
            return m, p
    raise FileNotFoundError(f"{name} not in ., runs/{run}/ or checkpoints/")


def cos_err(a, b):
    return 1.0 - (a * b).sum(-1)


GRID = [  # (flag, cfg field, type, help)
    ("tmr", "tmr", float, "TMR as a ratio (1.5 = 150 %%)"),
    ("weight-bits", "weight_bits", int, "signed weight bits (differential: bits-1 cell slices per column)"),
    ("adc-bits", "adc_bits", none_or(int), "ADC bits incl. sign; none = ideal"),
    ("dac-bits", "dac_bits", none_or(int), "DAC bits; none = ideal"),
    ("rows", "rows_per_read", int, "rows read at once per ADC conversion"),
    ("device-sigma", "device_sigma", float, "log-normal device spread"),
    ("read-noise", "read_noise", float, "read noise, fraction of RMS cell current"),
    ("wer", "wer_mean", float, "realised mean write-flip rate (0 = off)"),
    ("wer-ratio", "wer_ratio", float, "p(AP->P)/p(P->AP), overwrite programming only"),
    ("temp", "temp_c", float, "temperature in C (TMR derating)"),
    ("encoding", "encoding", str, "differential | reference"),
    ("programming", "programming", str, "reset_then_write | overwrite"),
    ("subtract-before-adc", "subtract_before_adc", lambda s: bool(int(s)), "1 analog, 0 digital"),
    ("recalibrate", "recalibrate_adc", lambda s: bool(int(s)), "1 = recalibrate ADC on the hot chip"),
]
EXTRA = [  # chip options that are not MTJConfig fields
    ("state-map", str, ["1=P"], "1=P | 1=AP"),
    ("dac-first", none_or(int), ["cfg"], "first-layer DAC bits; cfg = same as --dac-bits, none = exact"),
    ("n-reads", int, [1], "mitigation: read each column group n times and average"),
    ("adc-range", str, ["layer"], "mitigation: ADC full-scale per layer | slice | column (per physical column)"),
    ("digital", str, ["none"], "mitigation: layers kept on an exact 8-bit digital MAC, e.g. 3 (output) or 0,3"),
]


def fake_quant_net(net, bits=8):
    """The reference the ideal chip must reproduce: the same network with per-output-column
    `bits`-bit weights and exact biases (mtj.DigitalLinear). Comparing the chip with THIS, and
    not with the float net, keeps the self-test independent of how precision-hungry the chosen
    checkpoint happens to be (float vs 8-bit is 5.6e-4 1-cos on refined2 but 1.3e-2 on big
    refined2, which is far sharper). Works for GCNet and for MarginNet (`net.net` + `head`)."""
    from gcnet.mtj import DigitalLinear
    import copy
    m = copy.deepcopy(net).eval()
    seq = [DigitalLinear(mod.weight.detach(), mod.bias.detach(), bits=bits)
           if isinstance(mod, torch.nn.Linear) else mod for mod in m.net]
    m.net = torch.nn.Sequential(*seq)
    return m


def selftest(net, X, Xe, is_m=False):
    def f_float(X):
        return net.direction(X) if is_m else net(X)

    def f_chip(chip, X):
        if is_m:
            y = net.head(chip.raw(X))
            return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return chip(X)

    def f_fq(m, X):
        if is_m:
            y = net.head(m.raw(X))
            return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return m(X)

    ideal = dataclasses.replace(MTJConfig(), tmr=1e6, device_sigma=0.0, read_noise=0.0,
                                adc_bits=None, dac_bits=None, wer_mean=0.0)
    fq = fake_quant_net(net, bits=MTJConfig().weight_bits)   # what "ideal" must equal exactly
    ok = True
    for enc in ("differential", "reference"):
        for sm in ("1=P", "1=AP"):
            c = dataclasses.replace(ideal, encoding=enc)
            chip = MTJGCNet(net, c, X, chip_seed=0, state_map=sm)
            with torch.no_grad():
                e = cos_err(f_fq(fq, Xe), f_chip(chip, Xe))    # 0 expected: same integers
                e_float = cos_err(f_float(Xe), f_chip(chip, Xe))   # informational: 8-bit cost
            good = e.mean().item() < 1e-5
            ok &= good
            print(f"[selftest] {enc:12s} {sm:4s} ideal chip vs {MTJConfig().weight_bits}-bit fake-quant: "
                  f"1-cos mean {e.mean():.2e} max {e.max():.2e} {'OK' if good else 'FAIL'}"
                  f"  (vs float: {e_float.mean():.2e})")
    c = dataclasses.replace(ideal, tmr=1.5, wer_mean=1e-3, wer_ratio=10.0, programming="overwrite")
    r = MTJGCNet(net, c, X, chip_seed=1).stats()["realised_flip_rate"]
    good = abs(r - 1e-3) < 2e-4
    ok &= good
    print(f"[selftest] write errors 1e-3 (overwrite, ratio 10): realised {r:.2e} {'OK' if good else 'FAIL'}")
    print("[selftest]", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    f, d = FlightConfig(), MTJConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--model", default="gcnet_big_refined2.pt", help="reference float net (12 Dec: big refined2)")
    ap.add_argument("--margin", type=float, default=None, help="fly the T x k time-margin task (MarginNet(g=this)); "
                    "data from the margin run (--run big_m110)")
    ap.add_argument("--tol-km", type=float, default=300000.0, help="per-flight success threshold (frozen 300,000 km)")
    ap.add_argument("--out", default="sweep")
    ap.add_argument("--n", type=int, default=100, help="held-out flights per chip")
    ap.add_argument("--chips", type=int, default=3, help="chip instances per setting")
    ap.add_argument("--chip-offset", type=int, default=0, help="first chip seed (split runs across machines)")
    ap.add_argument("--open-loop-states", type=int, default=4000, help="eval states for the open-loop metric")
    ap.add_argument("--cal-states", type=int, default=8000, help="training states for DAC/ADC calibration")
    ap.add_argument("--dt", type=float, default=f.dt)
    ap.add_argument("--mode", default="zoh", choices=["zoh", "continuous"])
    ap.add_argument("--control-dt", type=float, default=f.control_dt)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--selftest", action="store_true")
    for flag, field, typ, h in GRID:
        ap.add_argument("--" + flag, type=typ, nargs="+", default=[getattr(d, field)], help=h)
    for flag, typ, default, h in EXTRA:
        ap.add_argument("--" + flag, type=typ, nargs="+", default=default, help=h)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device("cpu")   # small batches: CPU is as fast as the GPU here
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
    if a.selftest:
        raise SystemExit(0 if selftest(net, X, Xe, is_m) else 1)

    n = min(a.n, len(ev["T64"]))
    x0 = torch.as_tensor(ev["x_start"][:n]).float()
    T = torch.as_tensor(ev["T64"][:n]).float()
    od = os.path.join(rd, "mtj_sweep"); os.makedirs(od, exist_ok=True)
    csv_path = os.path.join(od, a.out + ".csv")
    with open(os.path.join(od, a.out + ".json"), "w") as fh:
        json.dump({**vars(a), "model_path": net_path}, fh, indent=2)

    keys = [field for _, field, _, _ in GRID] + ["state_map", "dac_first", "n_reads", "adc_range", "digital"]
    cols = ["model"] + keys + ["chip", "realised_flip_rate", "ol_err_vs_float_mean", "ol_err_vs_float_median",
                               "ol_err_vs_expert_mean", "ol_err_vs_expert_median", "pos_km_mean", "pos_km_median",
                               "pos_km_p95", "vel_ms_mean", "vel_ms_median", "vel_ms_p95", "pct_arrived",
                               "diverged", "seconds"]
    done = set()
    if os.path.isfile(csv_path):
        with open(csv_path) as fh:
            for r in csv.DictReader(fh):
                done.add(tuple(r[k] for k in ["model"] + keys + ["chip"]))
    fh = open(csv_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=cols)
    if not done:
        w.writeheader()

    def flight_stats(policy):
        if is_m:
            res = R.fly_tv(policy, x0, T, dt=a.dt, control_dt=a.control_dt)
        else:
            res = fly(policy, x0, T, dt=a.dt, mode=a.mode, control_dt=a.control_dt)
        p, v = res["pos_err_km"], res["vel_err_ms"]
        ok = torch.isfinite(p)
        q = lambda t, s: float(t[ok].quantile(s)) if ok.any() else float("nan")
        return dict(pos_km_mean=float(p[ok].mean()) if ok.any() else float("nan"), pos_km_median=q(p, .5),
                    pos_km_p95=q(p, .95), vel_ms_mean=float(v[ok].mean()) if ok.any() else float("nan"),
                    vel_ms_median=q(v, .5), vel_ms_p95=q(v, .95),
                    pct_arrived=float((p[ok] <= a.tol_km).float().mean()) if ok.any() else 0.0,
                    diverged=int((~ok).sum()))

    def emit(row):
        row = {k: ("none" if v is None else v) for k, v in row.items()}
        key = tuple(str(row[k]) for k in ["model"] + keys + ["chip"])
        w.writerow(row); fh.flush()
        return key

    with torch.no_grad():
        y_float = net.direction(Xe) if is_m else net(Xe)
        pol_float = R.plain_policy(net) if is_m else net
    base = {k: "-" for k in keys}
    fkey = tuple([a.model] + ["-"] * len(keys) + ["-1"])
    if fkey not in done:
        t0 = time.time()
        with torch.no_grad():
            st = flight_stats(pol_float)
        e = cos_err(y_float, De)
        emit({"model": a.model, **base, "chip": -1, "realised_flip_rate": 0.0, "ol_err_vs_float_mean": 0.0,
              "ol_err_vs_float_median": 0.0, "ol_err_vs_expert_mean": float(e.mean()),
              "ol_err_vs_expert_median": float(e.median()), **st, "seconds": time.time() - t0})
        print(f"[float] median miss {st['pos_km_median']:.4g} km, {st['vel_ms_median']:.3g} m/s, "
              f"{100*st['pct_arrived']:.0f}% < {a.tol_km/1e3:.0f}M km, "
              f"open-loop vs expert {float(e.mean()):.2e}")

    grid_vals = [getattr(a, flag.replace("-", "_")) for flag, _, _, _ in GRID] + [a.state_map, a.dac_first,
                                                                                 a.n_reads, a.adc_range, a.digital]
    combos = list(itertools.product(*grid_vals))
    print(f"[sweep] {len(combos)} settings x {a.chips} chips x {n} flights -> {csv_path}")
    for ci, combo in enumerate(combos):
        setting = dict(zip(keys, combo))
        cfg = dataclasses.replace(d, **{k: setting[k] for k in keys[:len(GRID)]})
        calib = None
        for chip in range(a.chip_offset, a.chip_offset + a.chips):
            row = {"model": a.model, **setting, "chip": chip}
            key = tuple(str("none" if row[k] is None else row[k]) for k in ["model"] + keys + ["chip"])
            if key in done:
                continue
            t0 = time.time()
            m = MTJGCNet(net, cfg, X, chip_seed=chip, state_map=setting["state_map"],
                         dac_bits_first=setting["dac_first"], calib=calib, n_reads=setting["n_reads"], adc_range=setting["adc_range"],
                         digital_layers=() if setting["digital"] == "none" else
                         tuple(int(i) for i in setting["digital"].split(",")))
            calib = m.calibration()        # same ideal reference for every chip of this setting
            with torch.no_grad():
                if is_m:
                    y = net.head(m.raw(Xe))
                    y = y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    st = flight_stats(R.raw_policy(m, net))
                else:
                    y = m(Xe)
                    st = flight_stats(m)
                ef, ee = cos_err(y_float, y), cos_err(y, De)
            row.update(realised_flip_rate=m.stats()["realised_flip_rate"],
                       ol_err_vs_float_mean=float(ef.mean()), ol_err_vs_float_median=float(ef.median()),
                       ol_err_vs_expert_mean=float(ee.mean()), ol_err_vs_expert_median=float(ee.median()),
                       **st, seconds=time.time() - t0)
            emit(row)
            short = " ".join(f"{k}={setting[k]}" for k in keys
                             if len(grid_vals[keys.index(k)]) > 1)
            print(f"[{ci + 1}/{len(combos)}] {short} chip {chip}: miss median {st['pos_km_median']:.4g} km "
                  f"(p95 {st['pos_km_p95']:.3g}), {st['vel_ms_median']:.3g} m/s, div {st['diverged']}, "
                  f"open-loop {float(ef.mean()):.2e} [{row['seconds']:.0f}s]")
    fh.close()
    print("[sweep] done:", csv_path)
