"""Rebuild a 27_chip_finetune.py result CSV from its console log, when the CSV itself was lost.

The log has one line per (chip, stage, read noise), e.g.
  gcnet_m110_hw_w8_s1.pt sigma 0.005 chip 20 after     rn 0.0005 reads 1: median 1.075e+05 km, 100% < 300k, 100% < 710k
Those lines carry median miss (4 significant digits) and % arriving (rounded to 1%). Velocity and fine-tune time
are not in the log, so those columns are left empty. Every rebuilt row is marked source=log.

  python scripts/42_csv_from_log.py LOG [LOG ...] --out rebuilt.csv [--iters 300 --lr 1e-5 --n 100]
  python scripts/42_csv_from_log.py --check LOG CSV    # compare a log with its real CSV (self-test)
"""
import argparse
import csv
import re
import sys

LINE = re.compile(
    r"^(?P<net>\S+\.pt) sigma (?P<sigma>[\d.eE+-]+) chip (?P<chip>\d+) (?P<stage>before|after)\s+"
    r"rn (?P<rn>[\d.eE+-]+) reads (?P<reads>\d+): median (?P<med>[\d.eE+-]+) km, "
    r"(?P<p300>[\d.]+)% < 300k, (?P<p710>[\d.]+)% < 710k")

COLS = ["net", "sigma", "dac", "adc", "meas_noise", "iters", "lr", "lr_end", "exact", "chip", "stage", "read_noise",
        "n", "n_reads", "median_km", "pct_arrived", "pct_under_710k", "vel_median_ms", "finetune_seconds", "source"]


def parse(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            m = LINE.match(line.strip())
            if m:
                rows.append(m.groupdict())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true", help="logs = [LOG, CSV]: compare and exit")
    ap.add_argument("--dac", default="none")
    ap.add_argument("--adc", default="none")
    ap.add_argument("--iters", default="300")
    ap.add_argument("--lr", default="1e-05")
    ap.add_argument("--n", default="100")
    a = ap.parse_args()

    if a.check:
        log, real = a.logs
        got = {(r["chip"], r["stage"], float(r["rn"])): r for r in parse(log)}
        bad = 0
        with open(real) as f:
            for r in csv.DictReader(f):
                k = (str(int(float(r["chip"]))), r["stage"], float(r["read_noise"]))
                g = got.get(k)
                ok = g is not None and abs(float(g["p300"]) - float(r["pct_arrived"])) < 0.6 \
                    and abs(float(g["med"]) / float(r["median_km"]) - 1) < 1e-3
                bad += not ok
                print(k, "ok" if ok else f"MISMATCH log={g and (g['p300'], g['med'])} csv={r['pct_arrived'], r['median_km']}")
        print("mismatches:", bad)
        sys.exit(1 if bad else 0)

    rows = [r for p in a.logs for r in parse(p)]
    if not rows:
        sys.exit("no result lines found")
    seen = {}
    for r in rows:  # keep the last line per (chip, stage, rn)
        seen[(r["chip"], r["stage"], r["rn"])] = r
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in seen.values():
            w.writerow([r["net"], r["sigma"], a.dac, a.adc, 0.0, a.iters, a.lr, "", True, r["chip"], r["stage"], r["rn"],
                        a.n, r["reads"], r["med"], r["p300"], r["p710"], "", "", "log"])
    print(f"wrote {len(seen)} rows to {a.out}")


if __name__ == "__main__":
    main()
