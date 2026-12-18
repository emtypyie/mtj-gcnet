"""Asymmetric MTJ error model for RQ3 (gap E Part E, docs/gap-E-asymmetric-errors.md).

Everything here acts on STORED CELL STATES (bool tensors, True = P / low resistance), never on
weights, so the same model serves the bit-sliced G&CNET crossbar (gcnet/mtj.py) and a binary
classifier. The network's own decoder (mtj.py) turns the corrupted states back into currents.

Hook into gcnet/mtj.py: set MTJConfig.wer_model = "gapE". MTJLinear._program then calls
program_states() below instead of its basic inline model, and keeps the achieved states in
layer.is_P / layer.ref_is_P (needed by ReadDisturb). wer_model = "basic" (default) leaves the
original mtj.py behaviour bit-for-bit unchanged.

Ingredients (the M0-M4 ladder of gap E Part D3; every number lives in config.MTJConfig):

1. Programming protocol decides which write directions occur (Part E-2.1).
     reset_then_write     all cells reset to P, then AP targets written: only P->AP writes can fail
     reset_ap_then_write  all cells reset to AP, then P targets written: only AP->P writes can fail
     overwrite            previous contents random (P with prob overwrite_prev_p); a cell that
                          already holds its target needs no write and never fails
     iid                  M0 abstraction: every cell flips with the same probability, whatever
                          its target. This is the symmetric baseline used by Stutz / Hirtzlin.
   write_verify_retries (ber_match="none" only): failed cells are re-written up to n times, so a
   raw per-pulse rate p becomes p^(n+1); see after_write_verify() for the matched modes.
2. Directional WER: p(AP->P) = wer_ratio * p(P->AP)  (Ray 2604.22574: 0.003 vs 0.09, ratio 30;
   Le 2025: ~100x the other way). With ber_match="none", wer_mean IS p(P->AP), so Ray's numbers
   are wer_mean=0.003, wer_ratio=30.
3. Per-cell log-normal spread of the WER (wer_lognormal_sigma, mean-one factor; Imamura 2209.13828).
4. Back-hopping cells (M3): a fraction backhop_frac of cells get an error FLOOR backhop_floor for
   writes in backhop_dir (Devolder 2006.05108; Yuan DATE 2023). Off by default.
5. Mean-BER matching (Part E-2.2). The target is a realised mean flip rate wer_mean over ALL
   stored cells, on the actual weight map:
     exact     exactly round(wer_mean * cells) flips (stochastic rounding), spread over the
               eligible cells in proportion to their per-cell rates. Two chips with the same
               wer_mean then have the same flip count, so symmetric vs asymmetric differ ONLY in
               where the flips land. Default.
     expected  scale the rates so the EXPECTED flip count equals the target (bisection).
     none      no matching; wer_mean is the nominal p(P->AP).
5b. Top-slice write protection (protect_top_slices = k, protect_factor): the write-error rate on
   the k most significant magnitude slices is multiplied by protect_factor (0.0 = a perfect extra
   verify / a redundant copy, 0.1 = one extra write-verify on a ~1e-2 raw rate). A flip on slice k
   moves a weight by 2^k quanta, so those cells are the ones that break a flight. With
   ber_match="exact" the realised flip count stays at wer_mean * cells, so protection is tested as
   "the same number of flips, none of them on the top slices". Back-hopping is a separate physical
   mechanism and is NOT scaled. slice_cell_fraction() gives the cell cost (k/K, i.e. 15 % at 14 bits
   for k = 2).
6. Read disturb (M4): ReadDisturb(chip, cfg) flips cells one way during inference (STT: AP->P,
   SOT: P->AP; Cho & Gupta 2306.05219), probability read_disturb_p per cell per read. One forward
   call of the chip = one read of every cell (each flight in a batch is its own chip copy at the
   same read index). Call .reset() before each new batch of flights.

Encoding (differential vs reference column) and state mapping (1=P vs 1=AP) are chip options of
mtj.py; this module reports how many cells sit in each write direction for them (exposure()) and
decodes the stored states back to integer weights (decoded_int_weights()) to measure the mean
weight shift (the "bias" asymmetric errors may cause, Part E-2.3).

Self-test:  cd code && python -m gcnet.mtj_errors   (or python scripts/16_mtj_errors.py --selftest)
"""
import dataclasses
import math

import torch

PROTOCOLS = ("reset_then_write", "reset_ap_then_write", "overwrite", "iid")


# ----------------------------------------------------------------------------------------
# helpers
def _stoch_round(x, gen, dev):
    lo = math.floor(x)
    return lo + int(torch.rand(1, generator=gen, device=dev).item() < (x - lo))


def _prev_states(want_P, cfg, gen):
    dev = want_P.device
    if cfg.programming == "reset_then_write":
        return torch.ones_like(want_P)
    if cfg.programming == "reset_ap_then_write":
        return torch.zeros_like(want_P)
    if cfg.programming == "overwrite":
        return torch.rand(want_P.shape, generator=gen, device=dev) < cfg.overwrite_prev_p
    raise ValueError(f"programming must be one of {PROTOCOLS}, got {cfg.programming!r}")


def exposure(want_P, cfg, gen=None):
    """How many cells need each write direction under cfg.programming (expected for overwrite).
    Use it to compare state mappings / encodings before flying anything."""
    n = want_P.numel()
    nP = int(want_P.sum())
    if cfg.programming == "iid":
        return {"cells": n, "target_P": nP, "need_PA": None, "need_AP": None}
    if cfg.programming == "overwrite":
        q = cfg.overwrite_prev_p
        return {"cells": n, "target_P": nP, "need_PA": q * (n - nP), "need_AP": (1 - q) * nP}
    prev = _prev_states(want_P, cfg, gen)
    return {"cells": n, "target_P": nP, "need_PA": int((prev & ~want_P).sum()),
            "need_AP": int((~prev & want_P).sum())}


def slice_cell_fraction(weight_bits, k, encoding="differential"):
    """Fraction of the chip's cells that live in the top k magnitude slices.

    A differential slice uses weight_bits - 1 magnitude slices on each of two columns, and the
    top-k slice index protects 2k of those 2K; the reference encoding uses weight_bits slices.
    So the cost is k/K in both cases. At 14 bits that is 15.4 % (k=2) and 23.1 % (k=3); at 8 bits
    it is 28.6 % and 42.9 %."""
    K = weight_bits - 1 if encoding == "differential" else weight_bits
    return min(1.0, max(0, k) / K)


def top_slice_mask(want_P, k):
    """Boolean mask over the bit-slice axis: True on the k most significant slices (highest bit
    index). Requires the 4-D cell layout (S, K, in, out) built by mtj.MTJLinear."""
    if want_P.dim() != 4:
        raise ValueError(f"protect_top_slices needs the (S, K, in, out) cell layout, got {tuple(want_P.shape)}")
    K = want_P.shape[1]
    m = torch.zeros(K, dtype=torch.bool, device=want_P.device)
    m[max(0, K - int(k)):] = True
    return m.view(1, K, 1, 1)


def _solve_scale(rel, target):
    """c such that sum(min(1, c*rel)) = target (rel >= 0). Returns inf if unreachable."""
    if target <= 0 or rel.numel() == 0:
        return 0.0
    if target >= int((rel > 0).sum()):
        return float("inf")
    lo, hi = 0.0, 1.0
    while torch.clamp(hi * rel, max=1.0).sum().item() < target:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if torch.clamp(mid * rel, max=1.0).sum().item() < target:
            lo = mid
        else:
            hi = mid
    return hi


# ----------------------------------------------------------------------------------------
# write errors
def program_states(want_P, cfg, gen):
    """Program target states want_P (bool, True = P) with directional write errors.

    Returns (got_P, info). info counts cells, writes needed per direction, failures per
    direction, back-hopping failures, the flip target and the effective p(P->AP)."""
    dev = want_P.device
    n = want_P.numel()
    info = {"cells": n, "need_PA": 0, "need_AP": 0, "fail_PA": 0, "fail_AP": 0,
            "backhop_fail": 0, "target_flips": 0.0, "p_PA_eff": 0.0, "protect_cells": 0}
    if cfg.wer_mean <= 0 and cfg.backhop_frac <= 0:
        return want_P.clone(), info

    # 1. which cells need a write, and in which direction --------------------------------
    if cfg.programming == "iid":
        need_PA = ~want_P            # "failing" means ending in the other state
        need_AP = want_P.clone()
        ratio = 1.0                  # M0 is symmetric by definition
    else:
        prev_P = _prev_states(want_P, cfg, gen)
        need_PA = prev_P & ~want_P   # P -> AP write; failure leaves the cell P
        need_AP = ~prev_P & want_P   # AP -> P write; failure leaves the cell AP
        ratio = cfg.wer_ratio
    info["need_PA"], info["need_AP"] = int(need_PA.sum()), int(need_AP.sum())

    # 2. relative per-cell failure rates: direction x log-normal spread --------------------
    rel = need_PA.float() + ratio * need_AP.float()
    s = cfg.wer_lognormal_sigma
    if s > 0:
        rel = rel * torch.exp(s * torch.randn(want_P.shape, generator=gen, device=dev) - 0.5 * s * s)

    # 2b. top-slice write protection: scale the rate down on the k most significant slices ----
    # (an extra verify, a redundant copy, or a safer protocol on those cells). With
    # ber_match="exact" a factor of 0 makes those cells ineligible, so the same total number of
    # flips is spread over the unprotected slices instead of being removed.
    k_prot = int(getattr(cfg, "protect_top_slices", 0) or 0)
    if k_prot > 0:
        mask = top_slice_mask(want_P, k_prot)
        rel = rel * torch.where(mask, torch.full((), float(getattr(cfg, "protect_factor", 0.0)),
                                                 device=dev, dtype=rel.dtype),
                                torch.ones((), device=dev, dtype=rel.dtype))
        info["protect_cells"] = int(mask.expand_as(want_P).sum())

    # 3. back-hopping cells: an error floor in one direction, drawn first -------------------
    fail = torch.zeros_like(want_P)
    if cfg.backhop_frac > 0:
        bh = torch.rand(want_P.shape, generator=gen, device=dev) < cfg.backhop_frac
        bh_need = bh & (need_PA if cfg.backhop_dir == "P->AP" else need_AP)
        fail = bh_need & (torch.rand(want_P.shape, generator=gen, device=dev) < cfg.backhop_floor)
        info["backhop_fail"] = int(fail.sum())
    rel = torch.where(fail, torch.zeros_like(rel), rel)

    # 4. scale to the requested mean BER ---------------------------------------------------
    target = cfg.wer_mean * n
    info["target_flips"] = target
    u = torch.rand(want_P.shape, generator=gen, device=dev)
    if cfg.wer_mean > 0:
        if cfg.ber_match == "exact":
            k = max(0, _stoch_round(target, gen, dev) - info["backhop_fail"])
            elig = rel > 0
            k = min(k, int(elig.sum()))
            if k > 0:
                # flip the k smallest u/rel: identical to "u < min(1, c*rel)" for the c that gives
                # exactly k flips, so relative rates (direction, spread) are kept exactly
                key = torch.where(elig, u / rel.clamp_min(1e-30), torch.full_like(u, float("inf")))
                idx = torch.topk(key.flatten(), k, largest=False).indices
                f = torch.zeros(n, dtype=torch.bool, device=dev)
                f[idx] = True
                fail |= f.view_as(want_P)
                kth = key.flatten()[idx].max().item()
                info["p_PA_eff"] = min(1.0, 1.0 / kth) if kth > 0 else 1.0
        elif cfg.ber_match == "expected":
            c = _solve_scale(rel.flatten(), max(0.0, target - info["backhop_fail"]))
            p = torch.clamp(c * rel, max=1.0) if math.isfinite(c) else (rel > 0).float()
            fail |= u < p
            info["p_PA_eff"] = min(1.0, c) if math.isfinite(c) else 1.0
        elif cfg.ber_match == "none":
            # raw per-pulse rates; write-verify with n retries leaves p^(n+1) (independent pulses)
            n_try = 1 + max(0, int(getattr(cfg, "write_verify_retries", 0)))
            fail |= u < torch.clamp(cfg.wer_mean * rel, max=1.0) ** n_try
            info["p_PA_eff"] = min(1.0, cfg.wer_mean) ** n_try
        else:
            raise ValueError(f"ber_match must be exact | expected | none, got {cfg.ber_match!r}")

    # 5. apply: a failed write leaves the cell in the state it should have left ------------
    fail_PA, fail_AP = fail & need_PA, fail & need_AP
    got_P = want_P.clone()
    got_P[fail_PA] = True
    got_P[fail_AP] = False
    info["fail_PA"], info["fail_AP"] = int(fail_PA.sum()), int(fail_AP.sum())
    return got_P, info


def after_write_verify(p_pa, ratio, retries):
    """Realised (p(P->AP), p(AP->P)/p(P->AP)) after write-verify with `retries` re-writes of failed
    cells, assuming independent pulses: p -> p^(retries+1). Note the ratio is raised to the same
    power, so write-verify makes errors rarer but MORE asymmetric (Ray's 0.003 / 0.09 with one
    retry: 9e-6 / 8.1e-3, ratio 900). Use it to pick wer_mean / wer_ratio for exact matching."""
    n = retries + 1
    p_ap = min(1.0, ratio * p_pa)
    return p_pa ** n, (p_ap ** n) / max(p_pa ** n, 1e-300)


def symmetric_twin(cfg, keep_spread=False):
    """The matched symmetric (M0) baseline for an asymmetric setting: same wer_mean and
    ber_match (so with "exact" the same flip count), i.i.d. flips on every cell, no direction,
    no back-hopping, no spread unless keep_spread. Read disturb is kept as is."""
    return dataclasses.replace(cfg, wer_model="gapE", programming="iid", wer_ratio=1.0,
                               backhop_frac=0.0,
                               wer_lognormal_sigma=cfg.wer_lognormal_sigma if keep_spread else 0.0)


# ----------------------------------------------------------------------------------------
# read disturb
class ReadDisturb:
    """One-way read disturb on a built MTJGCNet (needs wer_model="gapE" so layers keep is_P).

    Each cell in the susceptible state gets a geometric 'flip read' t (P(t = k) = p (1-p)^(k-1)).
    Before read k, cells with t < k have flipped: their conductance is multiplied by (1+TMR(T))
    for AP->P or divided by it for P->AP (the per-cell device spread is kept). Each forward call
    of the chip is one read."""

    def __init__(self, chip, cfg, seed=0):
        self.p, self.dir = cfg.read_disturb_p, cfg.read_disturb_dir
        if self.dir not in ("AP->P", "P->AP"):
            raise ValueError(f"read_disturb_dir must be AP->P or P->AP, got {self.dir!r}")
        self.layers = list(chip.layers)
        self.handles, self.state = [], []
        if self.p <= 0:
            return
        g = torch.Generator(device=chip.x_mean.device)
        g.manual_seed(7919 * seed + 3)
        for lay in self.layers:
            if not hasattr(lay, "is_P"):
                raise RuntimeError("layer has no is_P buffer: build the chip with wer_model='gapE'")
            st = {"k": 0, "Gc0": lay.Gc.clone(), "Gref0": lay.Gref.clone(), "flipped": 0,
                  "t": self._flip_times(lay.is_P, g),
                  "t_ref": self._flip_times(lay.ref_is_P, g) if lay.cfg.encoding == "reference" else None}
            st["fac"] = (1.0 + lay.tmr_T) if self.dir == "AP->P" else 1.0 / (1.0 + lay.tmr_T)
            self.state.append(st)
            self.handles.append(lay.register_forward_pre_hook(self._make_hook(lay, st)))

    def _flip_times(self, is_P, g):
        sus = ~is_P if self.dir == "AP->P" else is_P
        u = torch.rand(is_P.shape, generator=g, device=is_P.device).clamp_min(1e-12)
        t = torch.floor(torch.log(u) / math.log1p(-self.p)) + 1.0
        return torch.where(sus, t, torch.full_like(t, float("inf")))

    @staticmethod
    def _make_hook(lay, st):
        def hook(module, args):
            st["k"] += 1
            k = st["k"]
            m = st["t"] == (k - 1)                       # flipped during the previous read
            if m.any():
                in_f = lay.in_f
                view = lay.Gc[:, :, :in_f, :]
                view[m] = view[m] * st["fac"]
                st["flipped"] += int(m.sum())
                lay._Gm = None                           # mtj.py caches the matmul layout
            if st["t_ref"] is not None:
                mr = st["t_ref"] == (k - 1)
                if mr.any():
                    v = lay.Gref[:, :, :lay.in_f, :]
                    v[mr] = v[mr] * st["fac"]
                    st["flipped"] += int(mr.sum())
                    lay._Gm = None
        return hook

    def reset(self):
        """Restore the freshly programmed chip (call before each new batch of flights)."""
        for lay, st in zip(self.layers, self.state):
            lay.Gc.copy_(st["Gc0"]); lay.Gref.copy_(st["Gref0"])
            lay._Gm = None
            st["k"], st["flipped"] = 0, 0

    def remove(self):
        self.reset()
        for h in self.handles:
            h.remove()
        self.handles = []

    def stats(self):
        return {"reads": self.state[0]["k"] if self.state else 0,
                "flipped": sum(s["flipped"] for s in self.state)}


# ----------------------------------------------------------------------------------------
# analysis
def decoded_int_weights(lay, use_states="is_P"):
    """Integer weights (out, in) the stored states of an MTJLinear represent, ignoring analog
    effects (device spread, ADC). Compare with the error-free states to get the weight shift."""
    S = getattr(lay, use_states)
    bits = S if lay.state_map == "1=P" else ~S                       # (S, K, in, out)
    w2 = (2 ** torch.arange(lay.K, device=bits.device)).view(1, lay.K, 1, 1)
    vals = (bits.long() * w2).sum(1)                                 # (S, in, out)
    if lay.cfg.encoding == "differential":
        q = vals[0] - vals[1]
    else:
        if use_states == "want_P":                                   # intended reference: all "0"
            r = torch.zeros(lay.in_f, 1, dtype=torch.long, device=bits.device)
        else:
            rb = lay.ref_is_P if lay.state_map == "1=P" else ~lay.ref_is_P   # (1, 1, in, 1)
            r = rb[0, 0].long()
        q = vals[0] - (2 ** lay.K - 1) * r - 2 ** (lay.cfg.weight_bits - 1)
    return q.t()


def weight_shift_report(chip):
    """Per layer: mean and RMS shift of the integer weights caused by write errors.
    A non-zero MEAN is a systematic bias, which an output low-pass filter cannot remove."""
    rows = []
    for i, lay in enumerate(chip.layers):
        q = decoded_int_weights(lay, "is_P")
        q0 = decoded_int_weights(lay, "want_P")
        d = (q - q0).float()
        rows.append({"layer": i, "mean_shift": d.mean().item(), "rms_shift": d.pow(2).mean().sqrt().item(),
                     "changed_frac": (d != 0).float().mean().item()})
    return rows


# ----------------------------------------------------------------------------------------
# self-test
def selftest(verbose=True):
    """Checks the error model on synthetic states and on a small random GCNet chip."""
    from .config import MTJConfig
    from .model import GCNet
    from .mtj import MTJGCNet

    def say(*a):
        if verbose:
            print("[mtj_errors]", *a)

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        say(f"{name:58s} {'OK' if cond else 'FAIL'} {extra}")

    base = dataclasses.replace(MTJConfig(), wer_model="gapE", wer_lognormal_sigma=0.5, ber_match="exact")
    g = torch.Generator().manual_seed(0)
    want = torch.rand(200_000, generator=g) < 0.3            # 30 % of cells meant to be P

    # 1. reset_then_write: only P->AP failures, exact count
    c = dataclasses.replace(base, wer_mean=1e-2, programming="reset_then_write")
    got, inf = program_states(want, c, g)
    check("reset_then_write: only P->AP failures", inf["fail_AP"] == 0 and inf["fail_PA"] > 0)
    check("reset_then_write: no failure on P targets", bool((got[want]).all()))
    check("exact match: flips == round(target)", abs(int((got != want).sum()) - 2000) <= 1,
          f"({int((got != want).sum())} vs 2000)")
    c = dataclasses.replace(c, programming="reset_ap_then_write")
    _, inf = program_states(want, c, g)
    check("reset_ap_then_write: only AP->P failures", inf["fail_PA"] == 0 and inf["fail_AP"] > 0)

    # 2. overwrite: the per-write failure ratio equals wer_ratio (no spread, many cells)
    c = dataclasses.replace(base, wer_mean=5e-3, wer_ratio=30.0, programming="overwrite",
                            wer_lognormal_sigma=0.0)
    _, inf = program_states(want, c, g)
    r = (inf["fail_AP"] / inf["need_AP"]) / (inf["fail_PA"] / inf["need_PA"])
    check("overwrite ratio 30: realised p(AP->P)/p(P->AP) ~ 30", 20 < r < 45, f"({r:.1f})")

    # 3. Ray 2604.22574 nominal rates without matching (0.003 vs 0.09)
    c = dataclasses.replace(c, wer_mean=0.003, wer_ratio=30.0, ber_match="none")
    _, inf = program_states(want, c, g)
    pPA, pAP = inf["fail_PA"] / inf["need_PA"], inf["fail_AP"] / inf["need_AP"]
    check("ber_match=none: p(P->AP)~0.003, p(AP->P)~0.09",
          0.002 < pPA < 0.004 and 0.08 < pAP < 0.10, f"({pPA:.4f}, {pAP:.4f})")

    # 3b. write-verify with one retry squares the raw rates (and the ratio)
    c = dataclasses.replace(c, write_verify_retries=1)
    big = torch.rand(2_000_000, generator=g) < 0.5
    _, inf = program_states(big, c, g)
    pAP = inf["fail_AP"] / inf["need_AP"]
    pe, re_ = after_write_verify(0.003, 30.0, 1)
    check("write-verify 1 retry: p(AP->P) ~ 0.09^2 = 8.1e-3", 0.0072 < pAP < 0.0090, f"({pAP:.2e})")
    check("after_write_verify(0.003, 30, 1) = (9e-6, 900)", abs(pe - 9e-6) < 1e-12 and abs(re_ - 900) < 1e-6)

    # 4. expected matching hits the target on average
    c = dataclasses.replace(base, wer_mean=1e-2, wer_ratio=0.1, programming="overwrite", ber_match="expected")
    flips = [int((program_states(want, c, g)[0] != want).sum()) for _ in range(5)]
    m = sum(flips) / 5
    check("ber_match=expected: mean flips ~ target", abs(m - 2000) < 120, f"({m:.0f} vs 2000)")

    # 5. symmetric twin has the same flip count and no direction preference
    ca = dataclasses.replace(base, wer_mean=1e-2, wer_ratio=100.0, programming="overwrite")
    cs = symmetric_twin(ca)
    na = int((program_states(want, ca, g)[0] != want).sum())
    gs, ins = program_states(want, cs, g)
    ns = int((gs != want).sum())
    fP = ins["fail_AP"] / max(1, int(want.sum())); fA = ins["fail_PA"] / max(1, int((~want).sum()))
    check("symmetric twin: same flip count as asymmetric", na == ns or abs(na - ns) <= 1, f"({na} vs {ns})")
    check("symmetric twin: P and AP cells flip at the same rate", 0.8 < fP / fA < 1.25, f"({fP:.4f} vs {fA:.4f})")

    # 6. back-hopping floor
    c = dataclasses.replace(base, wer_mean=0.0, backhop_frac=0.05, backhop_floor=0.5,
                            backhop_dir="P->AP", programming="reset_then_write")
    _, inf = program_states(want, c, g)
    exp_bh = 0.05 * 0.5 * int((~want).sum())
    check("back-hopping: floor failures ~ frac*floor*need", abs(inf["backhop_fail"] - exp_bh) < 0.15 * exp_bh,
          f"({inf['backhop_fail']} vs {exp_bh:.0f})")

    # 6b. top-slice write protection: no flips on the top k slices, same total flip count
    want4 = torch.rand(2, 13, 50, 30, generator=g) < 0.3      # a 14-bit differential layer
    n4 = want4.numel()
    c0 = dataclasses.replace(base, wer_mean=1e-2, programming="overwrite", wer_lognormal_sigma=0.0)
    got0, _ = program_states(want4, c0, g)
    cp = dataclasses.replace(c0, protect_top_slices=2, protect_factor=0.0)
    gotp, infp = program_states(want4, cp, g)
    top = gotp[:, 11:] != want4[:, 11:]
    check("protection k=2 factor 0: zero flips on the top 2 slices", not bool(top.any()))
    check("protection k=2: total flips == unprotected (same mean BER)",
          abs(int((gotp != want4).sum()) - int((got0 != want4).sum())) <= 1,
          f"({int((gotp != want4).sum())} vs {int((got0 != want4).sum())})")
    check("protection k=2: protect_cells == 2 layers x 2 slices x 1500",
          infp["protect_cells"] == 2 * 2 * 50 * 30, f"({infp['protect_cells']})")
    c1 = dataclasses.replace(cp, protect_factor=1.0)
    g1, g2 = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
    check("protection with factor 1.0 is bit-identical to no protection",
          torch.equal(program_states(want4, c0, g1)[0], program_states(want4, c1, g2)[0]))
    c10 = dataclasses.replace(cp, protect_factor=0.1)
    got10, _ = program_states(want4, c10, g)
    f_top = int((got10[:, 11:] != want4[:, 11:]).sum()) / got10[:, 11:].numel()
    f_low = int((got10[:, :11] != want4[:, :11]).sum()) / got10[:, :11].numel()
    check("protection factor 0.1: top-slice flip rate ~10x lower", 0.02 < f_top / max(f_low, 1e-9) < 0.5,
          f"(top {f_top:.2e} vs low {f_low:.2e})")
    check("slice_cell_fraction(14, 2) = 2/13", abs(slice_cell_fraction(14, 2) - 2 / 13) < 1e-12)
    check("slice_cell_fraction(8, 3) = 3/7", abs(slice_cell_fraction(8, 3) - 3 / 7) < 1e-12)
    check("slice_cell_fraction(14, 3, reference) = 3/14",
          abs(slice_cell_fraction(14, 3, "reference") - 3 / 14) < 1e-12)

    # chip-level checks on a small random GCNet (no checkpoint needed)
    torch.manual_seed(0)
    net = GCNet().eval()
    X = torch.randn(4000, 6)
    Xe = torch.randn(500, 6)
    clean = dataclasses.replace(MTJConfig(), tmr=1.5, device_sigma=0.05, read_noise=0.0, wer_mean=0.0)

    # 7. hook with zero rates reproduces the basic chip exactly
    with torch.no_grad():   # calibration subsamples with the global RNG, so seed it for both
        torch.manual_seed(1); y0 = MTJGCNet(net, clean, X, chip_seed=3)(Xe)
        torch.manual_seed(1); y1 = MTJGCNet(net, dataclasses.replace(clean, wer_model="gapE"), X, chip_seed=3)(Xe)
    check("wer_model=gapE with zero rates == basic chip", torch.equal(y0, y1))

    # 8. realised chip flip rate (exact) and stats plumbing
    ce = dataclasses.replace(clean, wer_model="gapE", wer_mean=1e-3, wer_ratio=10.0, programming="overwrite")
    chip = MTJGCNet(net, ce, X, chip_seed=1)
    r = chip.stats()["realised_flip_rate"]
    check("chip realised flip rate ~ 1e-3 (exact)", abs(r - 1e-3) < 5e-5, f"({r:.2e})")

    # 8b. top-slice protection through the chip: top slices intact, flips only below
    cq = dataclasses.replace(ce, protect_top_slices=2, protect_factor=0.0)
    Lq = MTJGCNet(net, cq, X, chip_seed=1).layers[1]
    nflip = int((Lq.is_P != Lq.want_P).sum())
    check("chip protection k=2: no flips on the top 2 slices", nflip > 0 and
          torch.equal(Lq.is_P[:, Lq.K - 2:], Lq.want_P[:, Lq.K - 2:]), f"({nflip} flips, K={Lq.K})")

    # 9. decoded weights: error-free states decode to the quantised weights
    q0 = decoded_int_weights(chip.layers[1], "want_P")
    W = net.linear_layers()[1].weight
    q_ref = torch.clamp(torch.round(W / chip.layers[1].s_w.view(-1, 1)), -127, 127).long()
    check("decoded want_P == quantised weights (differential)", torch.equal(q0, q_ref))
    cr = dataclasses.replace(ce, encoding="reference")
    chip_r = MTJGCNet(net, cr, X, chip_seed=1)
    check("decoded want_P == quantised weights (reference)",
          torch.equal(decoded_int_weights(chip_r.layers[1], "want_P"), q_ref))

    # 10. read disturb: one-way, count matches 1-(1-p)^(reads-1)
    cd = dataclasses.replace(clean, wer_model="gapE", read_disturb_p=1e-3, read_disturb_dir="AP->P")
    chip = MTJGCNet(net, cd, X, chip_seed=2)
    rd = ReadDisturb(chip, cd, seed=0)
    with torch.no_grad():
        y_first = chip(Xe)
        for _ in range(199):
            chip(Xe)
    n_sus = sum(int((~l.is_P).sum()) for l in chip.layers)
    exp_f = n_sus * (1 - (1 - 1e-3) ** 199)
    got_f = rd.stats()["flipped"]
    check("read disturb: flips ~ n_sus * (1-(1-p)^(reads-1))", abs(got_f - exp_f) < 0.1 * exp_f,
          f"({got_f} vs {exp_f:.0f})")
    G_after = chip.layers[0].Gc.clone()
    G0 = rd.state[0]["Gc0"]
    check("read disturb: conductances only go up (AP->P)", bool((G_after >= G0 - 1e-15).all()))
    rd.reset()
    with torch.no_grad():
        y_reset = chip(Xe)
    check("read disturb: reset restores the programmed chip", torch.allclose(y_first, y_reset))
    rd.remove()

    # 11. report (no assert): mean weight shift, differential vs reference, reset_then_write
    for enc in ("differential", "reference"):
        cc = dataclasses.replace(clean, wer_model="gapE", wer_mean=1e-2, programming="reset_then_write",
                                 encoding=enc)
        rep = weight_shift_report(MTJGCNet(net, cc, X, chip_seed=5))
        say(f"weight shift, {enc:12s} WER 1e-2 reset_then_write: " +
            "  ".join(f"L{r['layer']} mean {r['mean_shift']:+.2f} rms {r['rms_shift']:.2f}" for r in rep))

    say("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if selftest() else 1)
