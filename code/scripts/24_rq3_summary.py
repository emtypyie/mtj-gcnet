"""RQ3 summary: per-setting chip scores and the paired asymmetric-vs-symmetric comparison.

Reads one or more CSVs written by 16_mtj_errors.py --twin and prints / writes Markdown tables.

Scoring follows the tolerance frozen by mema on 13 Dec 2026 (AGENTS.md section 7): a FLIGHT
succeeds if its final position miss is under 300,000 km, and a CHIP is scored by the percentage
of its flights that arrive, with the median chip miss as a backup. p95 is never a pass/fail
test. `pct_arrived` comes from the CSV (16_mtj_errors.py --tol-km); CSVs written before 13 Dec
have no per-flight data, so the arrival columns read "-" and only the miss columns are used.

    python scripts/24_rq3_summary.py --csv runs/big/mtj_sweep/rq3_prot_ow1.csv \
        --tol-km 300000 --out ../docs/review/artifacts/rq3-protection/rq3_tables.md
"""
import argparse
import csv
import os
from collections import defaultdict

PAIR_KEYS = ["model", "wer_mean", "wer_ratio", "programming", "encoding", "wer_lognormal_sigma",
             "backhop_frac", "read_disturb_p", "read_disturb_dir", "state_map",
             "protect_top_slices", "protect_factor", "chip"]
NUM_KEYS = ("pos_km_median", "pos_km_p95", "pos_km_mean", "vel_ms_median", "diverged",
            "realised_flip_rate", "w_rms_shift", "ol_err_vs_float_mean", "pct_arrived",
            "protect_frac")
# protection columns are absent from CSVs written before 13 Dec: default them to "off"
DEFAULTS = {"protect_top_slices": "0", "protect_factor": "0.0"}


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def median(xs):
    xs = sorted(x for x in xs if x == x)          # drops NaN
    if not xs:
        return float("nan")
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def fmt(x, spec=",.0f", dash="-"):
    return dash if x != x else format(x, spec)


def arr_s(xs):
    """Median arrival percentage of a list of per-chip fractions ('-' if the CSV has none)."""
    m = median(xs)
    return "-" if m != m else f"{100 * m:.1f}%"


def arr_mean(xs):
    """Pooled arrival percentage over all flights of the group (equal flight counts per chip)."""
    m = mean(xs)
    return "-" if m != m else f"{100 * m:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--tol-km", type=float, default=300_000.0,
                    help="per-flight success tolerance (frozen 13 Dec: 300,000 km)")
    ap.add_argument("--out", default=None, help="write the Markdown report here")
    ap.add_argument("--min-chips", type=int, default=1,
                    help="drop cells with fewer chips than this (skips arms still running)")
    a = ap.parse_args()

    rows = []
    for path in a.csv:
        part = list(csv.DictReader(open(path)))
        for r in part:
            for k, v in DEFAULTS.items():
                r.setdefault(k, v)
            r["_file"] = os.path.basename(path)
        rows += part
    for r in rows:
        for k in NUM_KEYS:
            r[k] = fnum(r.get(k, ""))
        for k in ("wer_mean", "wer_ratio"):
            r[k] = fnum(r[k])
        for k in ("protect_top_slices",):
            r[k] = int(float(r[k]))
        for k in ("protect_factor",):
            r[k] = fnum(r[k])

    has_arr = any(r["pct_arrived"] == r["pct_arrived"] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["wer_mean"], r["programming"], r["wer_ratio"], r["protect_top_slices"],
                r["protect_factor"], r["arm"])].append(r)
    clean = [r["pos_km_median"] for r in rows if r["wer_mean"] == 0]
    clean_km = median(clean) if clean else float("nan")
    if a.min_chips > 1:      # drop cells that are still running (partial chip counts)
        keep = {g for g, rs in groups.items() if len(rs) >= a.min_chips}
        rows = [r for r in rows if (r["wer_mean"], r["programming"], r["wer_ratio"],
                                    r["protect_top_slices"], r["protect_factor"], r["arm"]) in keep]
        groups = {g: rs for g, rs in groups.items() if g in keep}

    settings = sorted({g[:5] for g in groups})
    arms = [x for x in ("asym", "sym") if any(r["arm"] == x for r in rows)]

    def frac(g, key, thr):
        return sum(r[key] > thr for r in g) / len(g) if g else float("nan")

    L = []
    L.append("# RQ3 sweep summary: " + ", ".join(f"`{os.path.basename(p)}`" for p in a.csv) + "\n")
    L.append(f"Frozen scoring (mema, 13 Dec 2026): a **flight succeeds if its final miss is under "
             f"{a.tol_km:,.0f} km**; a **chip is scored by the % of its flights that arrive**, "
             f"with the median chip miss as a backup. p95 is not a pass/fail test. "
             f"`prot k` = number of protected (most significant) bit slices, `factor` = write-error "
             f"rate multiplier on them (0.0 = perfect extra verify). `cell cost` = the share of the "
             f"chip's cells that sit in those slices. The symmetric twin is matched on realised "
             f"flip count per chip seed.\n")

    arr_hdr = ("| median % arrived (chip) | % flights arrived | frac chips 100% arrived | "
               "frac chips < 50% arrived |" if has_arr else "")
    arr_sep = "|---|---|---|---|" if has_arr else ""
    L.append("## Per setting\n")
    L.append("| WER | protocol | wer_ratio | prot k | factor | cell cost | arm | chips | "
             "median realised flip rate | median chip miss (km) | frac chips median > tol |"
             + arr_hdr)
    L.append("|---|---|---|---|---|---|---|---|---|---|---|" + arr_sep)
    for w, p, ratio, k, fac in settings:
        for arm in arms:
            g = groups.get((w, p, ratio, k, fac, arm), [])
            if not g:
                continue
            cost = median([r["protect_frac"] for r in g])
            cost_s = "-" if cost != cost else f"{100 * cost:.1f}%"
            line = (f"| {w:g} | {p} | {ratio:g} | {k} | {fac:g} | "
                    f"{cost_s} | {arm} | {len(g)} | "
                    f"{median([r['realised_flip_rate'] for r in g]):.2e} | "
                    f"{median([r['pos_km_median'] for r in g]):,.0f} | "
                    f"{frac(g, 'pos_km_median', a.tol_km):.2f} |")
            if has_arr:
                arr = [r["pct_arrived"] for r in g]
                line += (f" {arr_s(arr)} | {arr_mean(arr)} | "
                         f"{sum(x >= 0.999999 for x in arr) / len(arr):.2f} | "
                         f"{sum(x < 0.5 for x in arr) / len(arr):.2f} |")
            L.append(line)

    L.append("\n## Pooled over protocols and ratios\n")
    L.append("| WER | prot k | arm | chips | median chip miss (km) | frac chips median > tol |"
             + arr_hdr)
    L.append("|---|---|---|---|---|---|" + arr_sep)
    pooled = sorted({(r["wer_mean"], r["protect_top_slices"]) for r in rows})
    for w, k in pooled:
        for arm in arms:
            g = [r for r in rows if r["wer_mean"] == w and r["protect_top_slices"] == k and r["arm"] == arm]
            if not g:
                continue
            line = (f"| {w:g} | {k} | {arm} | {len(g)} | "
                    f"{median([r['pos_km_median'] for r in g]):,.0f} | "
                    f"{frac(g, 'pos_km_median', a.tol_km):.2f} |")
            if has_arr:
                arr = [r["pct_arrived"] for r in g]
                line += (f" {arr_s(arr)} | {arr_mean(arr)} | "
                         f"{sum(x >= 0.999999 for x in arr) / len(arr):.2f} | "
                         f"{sum(x < 0.5 for x in arr) / len(arr):.2f} |")
            L.append(line)

    # ---------------------------------------------------------------- protection effect
    # Every chip seed has a k = 0 row and one row per protection setting, so the effect of
    # protection is measured on the SAME chips: same realised flip count, flips moved down.
    def by_chip(w, p, ratio, arm, k, fac):
        return {int(r["chip"]): r for r in groups.get((w, p, ratio, k, fac, arm), [])}

    prot = sorted({(r["wer_mean"], r["programming"], r["wer_ratio"], r["protect_top_slices"],
                    r["protect_factor"]) for r in rows if r["protect_top_slices"] > 0})
    if prot:
        L.append("\n## Protection effect (paired with k = 0 on the same chip seeds)\n")
        L.append("Same chip seed, same realised flip count, only the *placement* of the flips "
                 "differs. `d arrival` is the per-chip change in the % of flights that arrive "
                 "(percentage points); `helped`/`hurt` count chips that arrive on more/fewer "
                 "flights. `miss ratio` is median miss(protected) / median miss(k = 0) over the "
                 "paired chips. `chips > 3x clean` counts chips whose own median miss exceeds three "
                 "times the clean-chip median"
                 + (f" ({clean_km:,.0f} km)" if clean_km == clean_km else "") +
                 ", i.e. chips that write errors clearly damaged; that count does not depend on "
                 "the 300k flight tolerance.\n")
        L.append("| WER | protocol | wer_ratio | arm | prot k | factor | cell cost | pairs | "
                 "helped | hurt | mean d arrival | median d arrival | chips > 3x clean k0 -> k | "
                 "mean miss k0 -> k (km) | "
                 "median miss ratio |"
                 + (" median % arrived k0 -> k |" if has_arr else ""))
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if has_arr else ""))
        for w, p, ratio, k, fac in prot:
            for arm in arms:
                base = by_chip(w, p, ratio, arm, 0, 0.0)
                g = groups.get((w, p, ratio, k, fac, arm), [])
                cur = by_chip(w, p, ratio, arm, k, fac)
                pairs = [(base[c], cur[c]) for c in base.keys() & cur.keys()]
                if not pairs:
                    continue
                d_arr = [100 * (rc["pct_arrived"] - rb["pct_arrived"]) for rb, rc in pairs
                         if rb["pct_arrived"] == rb["pct_arrived"] and rc["pct_arrived"] == rc["pct_arrived"]]
                ratios = [rc["pos_km_median"] / rb["pos_km_median"] for rb, rc in pairs
                          if rb["pos_km_median"] > 0 and rc["pos_km_median"] == rc["pos_km_median"]]
                cost = median([r["protect_frac"] for r in g])
                bad0 = bad1 = "-"
                if clean_km == clean_km:
                    bad0 = f"{sum(rb['pos_km_median'] > 3 * clean_km for rb, _ in pairs) / len(pairs):.2f}"
                    bad1 = f"{sum(rc['pos_km_median'] > 3 * clean_km for _, rc in pairs) / len(pairs):.2f}"
                line = (f"| {w:g} | {p} | {ratio:g} | {arm} | {k} | {fac:g} | "
                        f"{'-' if cost != cost else f'{100 * cost:.1f}%'} | {len(pairs)} | "
                        f"{sum(1 for x in d_arr if x > 0)} | {sum(1 for x in d_arr if x < 0)} | "
                        f"{('+' if mean(d_arr) >= 0 else '') + format(mean(d_arr), '.1f') if d_arr else '-'} | "
                        f"{('+' if median(d_arr) >= 0 else '') + format(median(d_arr), '.1f') if d_arr else '-'} | "
                        f"{bad0} -> {bad1} | "
                        f"{mean([rb['pos_km_median'] for rb, _ in pairs]):,.0f} -> "
                        f"{mean([rc['pos_km_median'] for _, rc in pairs]):,.0f} | "
                        f"{median(ratios):.3f} |")
                if has_arr:
                    line += (f" {arr_s([rb['pct_arrived'] for rb, _ in pairs])} -> "
                             f"{arr_s([rc['pct_arrived'] for _, rc in pairs])} |")
                L.append(line)

    L.append("\n## Paired asymmetric vs symmetric twin\n")
    L.append("Same chip seed per pair, so the symmetric arm has the same realised flip count. "
             "Ratio = asym / sym chip median miss; >1 means the asymmetric directionality hurt.\n")
    L.append("| WER | protocol | wer_ratio | prot k | factor | pairs | asym worse (miss) | "
             "median asym (km) | median sym (km) | median ratio | p90 ratio |"
             + (" median % arrived asym / sym | pairs asym arrives less |" if has_arr else ""))
    L.append("|---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|---|" if has_arr else ""))
    for w, p, ratio, k, fac in settings:
        asym = {tuple(r[x] for x in PAIR_KEYS): r for r in groups.get((w, p, ratio, k, fac, "asym"), [])}
        sym = {tuple(r[x] for x in PAIR_KEYS): r for r in groups.get((w, p, ratio, k, fac, "sym"), [])}
        pairs = [(asym[x], sym[x]) for x in asym.keys() & sym.keys()]
        if not pairs:
            continue
        ratios, worse = [], 0
        for ra, rs in pairs:
            if rs["pos_km_median"] > 0 and ra["pos_km_median"] == ra["pos_km_median"]:
                ratios.append(ra["pos_km_median"] / rs["pos_km_median"])
                worse += ra["pos_km_median"] > rs["pos_km_median"]
        ratios.sort()
        p90 = ratios[int(0.9 * (len(ratios) - 1))] if ratios else float("nan")
        line = (f"| {w:g} | {p} | {ratio:g} | {k} | {fac:g} | {len(pairs)} | {worse} | "
                f"{median([ra['pos_km_median'] for ra, _ in pairs]):,.0f} | "
                f"{median([rs['pos_km_median'] for _, rs in pairs]):,.0f} | "
                f"{median(ratios):.3f} | {p90:.3f} |")
        if has_arr:
            aa = [ra["pct_arrived"] for ra, _ in pairs]
            ss = [rs["pct_arrived"] for _, rs in pairs]
            line += (f" {arr_s(aa)} / {arr_s(ss)} | {sum(x < y for x, y in zip(aa, ss))} |")
        L.append(line)

    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w").write(txt)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
