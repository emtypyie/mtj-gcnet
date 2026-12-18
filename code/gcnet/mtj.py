"""Simulated MTJ crossbar for the G&CNET (week 6; RQ2-RQ4, hooks for RQ3 / gap E Part E).

What is simulated (per linear layer y = W x + b; the 4 weight matrices go on the crossbar,
the 387 biases and the input standardisation stay digital and exact):

1. Weights -> 8-bit signed integers (per-layer scale), bit-sliced onto binary MTJ cells.
   * encoding="differential": magnitude bits (weight_bits-1 = 7) on a positive and a negative
     column; a weight w>0 uses the + column, w<0 the - column.
   * encoding="reference": offset-binary (q + 2^(B-1)) on one column of weight_bits = 8 slices,
     minus one shared reference column of all-"0" cells per row group.
2. Bit -> cell state through state_map ("1=P": a 1 is the low-resistance P state).
   G_P = 1/R_P, G_AP = 1/(R_P (1+TMR)). Each cell gets a fixed log-normal device spread.
3. Write errors (off unless wer_mean > 0), applied to STORED CELL STATES (gap E Part E-2):
   * programming="reset_then_write": all cells reset to P, then cells meant to be AP are
     written P->AP; only failed P->AP writes are possible (they stay P).
   * programming="overwrite": previous contents random; P->AP writes fail with p_PA,
     AP->P writes fail with p_AP = wer_ratio * p_PA; cells that need no write never fail.
   * p_PA is chosen so the REALISED mean flip rate over all cells equals wer_mean (Part E-2),
     with a per-cell log-normal spread of the rates (wer_lognormal_sigma).
4. Inputs through a DAC (range = calibrated percentile). The first layer's input (standardised
   state) is signed (dac_bits incl. sign); hidden-layer inputs are softplus outputs (>= 0), so
   they use a unipolar DAC with all 2^dac_bits - 1 codes on the positive side (dac_unipolar).
5. Rows are read rows_per_read at a time. Column current I = sum_i v_i G_ij (+ Gaussian read
   noise, read_noise x RMS cell current, fresh on every read).
   * subtract_before_adc=True: (I+ - I-) or (I_col - I_ref) is formed in analog, then digitised.
   * False: each column is digitised on its own and subtracted digitally; the shared baseline
     current (G_AP sum v) then uses up ADC range. This is how TMR and ADC bits interact.
6. ADC: adc_bits signed, range calibrated once on an IDEAL copy of the chip at 25 C
   (adc_clip_percentile of |current| on calibration states). recalibrate_adc=True calibrates
   on the actual chip at its actual temperature instead (the "cheap fix" arm of RQ4).
7. Decoding uses the CALIBRATION-TIME nominal conductance step (G_P - G_AP at 25 C); at higher
   temperature the real step shrinks (TMR(T) = TMR * (1 - (1 - tmr_scale_at_125c)(T-25)/100),
   R_P constant), so the chip silently reads smaller weights unless recalibrated.

Gap E error model (wer_model="gapE"): back-hopping, iid symmetric baseline, exact BER matching and
read disturb live in gcnet/mtj_errors.py. Not modelled yet: IR drop, ADC nonlinearity.
Setting tmr=1e6, device_sigma=0, read_noise=0, adc_bits=None, dac_bits=None reproduces the
8-bit-quantised float network (checked in scripts/14_mtj_sweep.py --selftest).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GCNet


def tmr_at(cfg):
    return cfg.tmr * (1.0 - (1.0 - cfg.tmr_scale_at_125c) * (cfg.temp_c - 25.0) / 100.0)


def _quantize_sym(x, bits, scale):
    """Signed uniform quantiser with 2^(bits-1)-1 levels each side; bits=None -> identity."""
    if bits is None:
        return x
    n = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(x / scale), -n, n) * scale


def _quantize_unsigned(x, bits, scale):
    """Unipolar quantiser 0 .. 2^bits-1 (for softplus outputs, which are never negative)."""
    if bits is None:
        return x
    n = 2 ** bits - 1
    return torch.clamp(torch.round(x / scale), 0, n) * scale


class MTJLinear(nn.Module):
    """One linear layer mapped onto a simulated MTJ crossbar (one 'chip' instance)."""

    def __init__(self, W, b, cfg, gen, state_map="1=P", per_column_scale=True, dac_bits="cfg",
                 dac_unipolar=True):
        super().__init__()
        self.cfg_dac_unipolar = dac_unipolar
        self.cfg, self.state_map = cfg, state_map
        self.dac_bits = cfg.dac_bits if dac_bits == "cfg" else dac_bits   # None = ideal input
        out_f, in_f = W.shape
        dev = W.device
        R = cfg.rows_per_read
        self.in_f, self.out_f = in_f, out_f
        self.G = math.ceil(in_f / R)              # row groups per column
        self.pad = self.G * R - in_f
        self.register_buffer("bias", b.detach().clone())

        # --- 1. quantise + bit-slice --------------------------------------------------
        B = cfg.weight_bits
        qmax = 2 ** (B - 1) - 1
        # weight scale: one per output column (applied digitally after the ADC) or one per layer
        amax = W.abs().amax(1, keepdim=True) if per_column_scale else W.abs().max().expand(out_f, 1)
        s_w = amax.clamp_min(1e-12) / qmax                                         # (out, 1)
        self.register_buffer("s_w", s_w.view(1, out_f))
        q = torch.clamp(torch.round(W / s_w), -qmax, qmax).to(torch.int64)          # (out, in)
        if cfg.encoding == "differential":
            K = B - 1
            mags = torch.stack([q.clamp_min(0), (-q).clamp_min(0)], 0)            # (2, out, in)
            bits = torch.stack([(mags >> k) & 1 for k in range(K)], 1)            # (2, K, out, in)
        elif cfg.encoding == "reference":
            K = B
            off = q + 2 ** (B - 1)                                                 # 1..255
            bits = torch.stack([(off >> k) & 1 for k in range(K)], 0)[None]       # (1, K, out, in)
        else:
            raise ValueError(cfg.encoding)
        self.K = K
        bits = bits.permute(0, 1, 3, 2).bool()                                     # (S, K, in, out)

        # --- 2. intended cell states (1 = P / low R by default) -------------------------
        self.sign = 1.0 if state_map == "1=P" else -1.0     # "1=AP" inverts the read-out
        want_P = bits if state_map == "1=P" else ~bits
        ref_bits = torch.zeros(1, 1, in_f, 1, dtype=torch.bool, device=dev)       # reference: all "0"
        ref_P = ref_bits if state_map == "1=P" else ~ref_bits

        # --- 3. write errors on stored states -------------------------------------------
        self.flip_stats = {"cells": 0, "flipped": 0}
        is_P = self._program(want_P, cfg, gen)
        ref_is_P = self._program(ref_P, cfg, gen) if cfg.encoding == "reference" else ref_P
        # intended and achieved states, kept for gcnet/mtj_errors.py (read disturb, weight-shift report)
        self.register_buffer("want_P", want_P, persistent=False)
        self.register_buffer("is_P", is_P, persistent=False)
        self.register_buffer("ref_is_P", ref_is_P, persistent=False)

        # --- conductances with fixed device spread (per chip) ------------------------
        self.tmr_T = tmr_at(cfg)
        self.r_p = cfg.r_p_ohm

        def conduct(stateP):
            r = torch.where(stateP, torch.full_like(stateP, 1.0, dtype=torch.float32),
                            torch.full_like(stateP, 1.0 + self.tmr_T, dtype=torch.float32)) * self.r_p
            if cfg.device_sigma > 0:
                r = r * torch.exp(cfg.device_sigma * torch.randn(r.shape, generator=gen, device=dev))
            return 1.0 / r

        Gc, Gref = conduct(is_P), conduct(ref_is_P)
        if self.pad:   # padded rows (last row group not full) have no cells
            Gc = F.pad(Gc, (0, 0, 0, self.pad)); Gref = F.pad(Gref, (0, 0, 0, self.pad))
        self.register_buffer("Gc", Gc)                                              # (S, K, G*R, out)
        self.register_buffer("Gref", Gref)                                          # (1, 1, G*R, 1)
        # nominal values the decoder believes (calibration-time, 25 C)
        self.gP_nom = 1.0 / self.r_p
        self.gAP_nom = 1.0 / (self.r_p * (1.0 + cfg.tmr))
        self.dG_nom = self.gP_nom - self.gAP_nom
        self._Gm = None            # cached matmul layout of Gc (see _mats)
        self.x_scale = None        # DAC step, set by calibrate()
        self.dac_unsigned = False  # set by calibrate(): True if inputs are never negative
        self.i_scale = None        # ADC step, set by calibrate()
        self.gen = gen

    # ------------------------------------------------------------------------------
    def _program(self, want_P, cfg, gen):
        """Return achieved states after programming with write errors (gap E Part E-2)."""
        if getattr(cfg, "wer_model", "basic") == "gapE":     # full gap E model, gcnet/mtj_errors.py
            from .mtj_errors import program_states
            got_P, info = program_states(want_P, cfg, gen)
            for k in ("cells", "fail_PA", "fail_AP", "backhop_fail"):
                self.flip_stats[k] = self.flip_stats.get(k, 0) + info[k]
            self.flip_stats["flipped"] += info["fail_PA"] + info["fail_AP"]
            return got_P
        if cfg.wer_mean <= 0:
            self.flip_stats["cells"] += want_P.numel()
            return want_P.clone()
        dev = want_P.device
        if cfg.programming == "reset_then_write":
            prev_P = torch.ones_like(want_P)
        elif cfg.programming == "overwrite":
            prev_P = torch.rand(want_P.shape, generator=gen, device=dev) < 0.5
        else:
            raise ValueError(cfg.programming)
        need_PA = prev_P & ~want_P            # P -> AP writes
        need_AP = ~prev_P & want_P            # AP -> P writes
        n, nPA, nAP = want_P.numel(), int(need_PA.sum()), int(need_AP.sum())
        denom = nPA + cfg.wer_ratio * nAP
        p_PA = min(1.0, cfg.wer_mean * n / denom) if denom > 0 else 0.0
        p_AP = min(1.0, cfg.wer_ratio * p_PA)
        spread = torch.ones(want_P.shape, device=dev)
        if cfg.wer_lognormal_sigma > 0:
            s = cfg.wer_lognormal_sigma
            spread = torch.exp(s * torch.randn(want_P.shape, generator=gen, device=dev) - 0.5 * s * s)
        u = torch.rand(want_P.shape, generator=gen, device=dev)
        fail_PA = need_PA & (u < (p_PA * spread).clamp(max=1.0))   # stays P
        fail_AP = need_AP & (u < (p_AP * spread).clamp(max=1.0))   # stays AP
        got_P = want_P.clone()
        got_P[fail_PA] = True
        got_P[fail_AP] = False
        self.flip_stats["cells"] += n
        self.flip_stats["flipped"] += int(fail_PA.sum() + fail_AP.sum())
        return got_P

    # ------------------------------------------------------------------------------
    def _mats(self):
        """Conductances laid out for one batched matmul per row group: (G, R, S*K*out)."""
        if getattr(self, "_Gm", None) is None or self._Gm.device != self.Gc.device:
            S = self.Gc.shape[0]
            Gc = self.Gc.view(S, self.K, self.G, -1, self.out_f).permute(2, 3, 0, 1, 4)
            self._Gm = Gc.reshape(self.G, -1, S * self.K * self.out_f).contiguous()
            self._Gm2 = self._Gm ** 2
            self._Gr = self.Gref.view(self.G, -1, 1).contiguous()           # (G, R, 1)
            self._Gr2 = self._Gr ** 2
        return self._Gm, self._Gm2, self._Gr, self._Gr2

    def _currents(self, v, noisy=True):
        """v: (B, in) DAC voltages -> column partial currents (B, S, K, G, out) and ref (B, G)."""
        Bn = v.shape[0]
        if self.pad:
            v = F.pad(v, (0, self.pad))
        vg = v.view(Bn, self.G, -1).transpose(0, 1)                          # (G, B, R)
        Gm, Gm2, Gr, Gr2 = self._mats()
        S = self.Gc.shape[0]
        I = torch.bmm(vg, Gm)                                                # (G, B, S*K*out)
        Iref = torch.bmm(vg, Gr)[..., 0]                                     # (G, B)
        rn = self.cfg.read_noise
        if noisy and rn > 0:
            # per-cell current noise -> group noise std = rn * sqrt(sum (v G)^2)
            v2 = vg ** 2
            I = I + rn * torch.sqrt(torch.bmm(v2, Gm2)) * torch.randn(I.shape, generator=self.gen, device=I.device)
            Iref = Iref + rn * torch.sqrt(torch.bmm(v2, Gr2)[..., 0]) * torch.randn(
                Iref.shape, generator=self.gen, device=I.device)
        I = I.view(self.G, Bn, S, self.K, self.out_f).permute(1, 2, 3, 0, 4)  # (B, S, K, G, out)
        return I, Iref.t()

    def _adc_inputs(self, I, Iref, v):
        """What the ADC sees, depending on encoding / where subtraction happens."""
        cfg = self.cfg
        if cfg.encoding == "differential":
            if cfg.subtract_before_adc:
                return [I[:, 0] - I[:, 1]], None                     # one signed difference per slice
            return [I[:, 0], I[:, 1]], None                           # two columns, subtract later
        if cfg.subtract_before_adc:
            return [I[:, 0] - Iref[:, None, :, None]], None
        return [I[:, 0], Iref[:, None, :, None].expand_as(I[:, 0])], None

    def calibrate(self, x_cal):
        """Set DAC and ADC ranges from calibration inputs (call on the reference chip)."""
        p = self.cfg.adc_clip_percentile / 100.0
        xa = x_cal.abs().flatten()
        xr = torch.quantile(xa[torch.randperm(len(xa))[:200_000]], p).item() if len(xa) else 1.0
        # softplus outputs are >= 0, so hidden layers use a unipolar DAC (all codes on one side)
        self.dac_unsigned = bool(x_cal.min() >= 0) and self.cfg_dac_unipolar
        if self.dac_bits is not None:
            levels = (2 ** self.dac_bits - 1) if self.dac_unsigned else (2 ** (self.dac_bits - 1) - 1)
            self.x_scale = max(xr, 1e-12) / levels
        v = self._dac(x_cal)
        I, Iref = self._currents(v, noisy=False)
        sigs = [s.abs() for s in self._adc_inputs(I, Iref, v)[0]]           # each (B, K, G, out)
        sig = torch.cat([s.flatten() for s in sigs])
        ir = torch.quantile(sig[torch.randperm(len(sig))[:500_000]], p).item()
        if self.cfg.adc_bits is not None:
            lv = 2 ** (self.cfg.adc_bits - 1) - 1
            if self.adc_range == "layer":            # one full-scale for every column of the layer
                self.i_scale = max(ir, 1e-30) / lv
            else:
                # mitigation: full-scale set per bit slice ("slice") or per physical column
                # ("column" = per slice and output). High slices hold mostly 0 bits, so their
                # currents are small and a shared range wastes ADC codes exactly where errors
                # are multiplied by 2^k.
                a = torch.stack(sigs, 0).amax(0) if len(sigs) > 1 else sigs[0]  # (B, K, G, out)
                if self.adc_range == "slice":
                    a = a.permute(1, 0, 2, 3).reshape(self.K, -1)
                    sub = a[:, torch.randperm(a.shape[1])[:200_000]]
                    r = torch.quantile(sub, p, dim=1).view(1, self.K, 1, 1)
                else:
                    a = a.permute(1, 3, 0, 2).reshape(self.K, self.out_f, -1)
                    sub = a[..., torch.randperm(a.shape[2])[:20_000]]
                    r = torch.quantile(sub, p, dim=2).view(1, self.K, 1, self.out_f)
                self.i_scale = r.clamp_min(ir * 1e-3) / lv
        return xr, ir

    def _dac(self, x):
        if self.dac_unsigned:
            return _quantize_unsigned(x, self.dac_bits, self.x_scale or 1.0)
        return _quantize_sym(x, self.dac_bits, self.x_scale or 1.0)

    adc_range = "layer"   # "layer" | "slice" | "column" (see calibrate)
    n_reads = 1   # mitigation: read every column group n times and average the ADC codes

    def forward(self, x):
        cfg = self.cfg
        v = self._dac(x)
        d = 0.0
        for _ in range(self.n_reads):
            I, Iref = self._currents(v, noisy=True)
            sigs, _ = self._adc_inputs(I, Iref, v)
            q = [_quantize_sym(s, cfg.adc_bits, 1.0 if self.i_scale is None else self.i_scale) for s in sigs]
            d = d + (q[0] if len(q) == 1 else q[0] - q[1])                # (B, K, G, out)
        d = d.sum(2) / self.n_reads                                        # digital partial-sum add
        # the shared G_AP baseline cancels in the (+ minus -) or (column minus reference) difference
        slice_dot = self.sign * d / self.dG_nom                            # ~ sum_i v_i bit_ik
        w2 = (2.0 ** torch.arange(self.K, device=x.device, dtype=x.dtype)).view(1, self.K, 1)
        acc = (slice_dot * w2).sum(1)                                      # (B, out) integer-weight dot
        if cfg.encoding == "reference":
            acc = acc - (2 ** (cfg.weight_bits - 1)) * v.sum(1, keepdim=True)
        return acc * self.s_w + self.bias


class DigitalLinear(nn.Module):
    """Mitigation (hybrid chip): a layer kept on a small digital MAC unit instead of the crossbar.
    Weights are int (per-column scale, weight_bits) and the arithmetic is exact."""

    def __init__(self, W, b, bits=8):
        super().__init__()
        qmax = 2 ** (bits - 1) - 1
        s_w = W.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
        self.register_buffer("Wq", torch.clamp(torch.round(W / s_w), -qmax, qmax) * s_w)
        self.register_buffer("bias", b.detach().clone())
        self.flip_stats = {"cells": 0, "flipped": 0}
        self.x_scale = self.i_scale = None
        self.dac_unsigned = False

    def calibrate(self, x_cal):
        return None, None

    def forward(self, x):
        return F.linear(x, self.Wq, self.bias)


class MTJGCNet(nn.Module):
    """A GCNet whose four weight matrices run on one simulated MTJ chip."""

    def __init__(self, net: GCNet, cfg, x_cal, chip_seed=0, state_map="1=P",
                 per_column_scale=True, dac_bits_first="cfg", dac_unipolar=True, calib=None,
                 n_reads=1, digital_layers=(), digital_bits=8, adc_range="layer"):
        """dac_bits_first: DAC resolution for the first layer's input (the standardised state);
        "cfg" = same as the others, None = exact (state fed digitally / high-res).
        calib: optional list of (x_scale, i_scale, dac_unsigned) per layer from an earlier chip
        with the same ideal settings (see .calibration()); skips rebuilding the ideal copy."""
        super().__init__()
        dev = net.x_mean.device
        self.register_buffer("x_mean", net.x_mean.clone())
        self.register_buffer("x_std", net.x_std.clone())
        gen = torch.Generator(device=dev); gen.manual_seed(10_007 * chip_seed + 17)
        lins = net.linear_layers()
        self.opts = dict(state_map=state_map, per_column_scale=per_column_scale,
                         dac_unipolar=dac_unipolar)
        self.dac_first = dac_bits_first
        with torch.no_grad():
            self.layers = nn.ModuleList([
                MTJLinear(l.weight.float(), l.bias.float(), cfg, gen, **self.opts,
                          dac_bits=dac_bits_first if i == 0 else "cfg")
                for i, l in enumerate(lins)])
            # hybrid: chosen layers run on an exact digital MAC (0 = first, 3 = output layer)
            for i in digital_layers:
                l = lins[i]
                self.layers[i] = DigitalLinear(l.weight.float(), l.bias.float(), digital_bits)
            for lay in self.layers:
                lay.n_reads = int(n_reads)
                lay.adc_range = adc_range
            self.adc_range = adc_range
            if calib is not None and not cfg.recalibrate_adc:
                for lay, (xs, isc, uns) in zip(self.layers, calib):
                    lay.x_scale, lay.i_scale, lay.dac_unsigned = xs, isc, uns
            else:
                self._calibrate(net, cfg, x_cal)

    def calibration(self):
        return [(l.x_scale, l.i_scale, l.dac_unsigned) for l in self.layers]

    @torch.no_grad()
    def _calibrate(self, net, cfg, x_cal):
        """ADC/DAC ranges from an IDEAL copy at 25 C (no spread, no errors, no noise), unless
        recalibrate_adc, in which case this chip itself (at its temperature) is used."""
        import dataclasses
        if cfg.recalibrate_adc:
            ref_layers = self.layers
        else:
            ideal = dataclasses.replace(cfg, device_sigma=0.0, read_noise=0.0, wer_mean=0.0, temp_c=25.0,
                                        backhop_frac=0.0, read_disturb_p=0.0)
            g = torch.Generator(device=x_cal.device); g.manual_seed(0)
            ref_layers = [MTJLinear(l.weight.float(), l.bias.float(), ideal, g, **self.opts,
                                    dac_bits=self.dac_first if i == 0 else "cfg")
                          for i, l in enumerate(net.linear_layers())]
            for r in ref_layers:
                r.adc_range = self.adc_range
        h = (x_cal - self.x_mean) / self.x_std
        for i, (lay, ref) in enumerate(zip(self.layers, ref_layers)):
            ref.calibrate(h)
            lay.x_scale, lay.i_scale, lay.dac_unsigned = ref.x_scale, ref.i_scale, ref.dac_unsigned
            # propagate with the exact float layer so every layer sees realistic inputs
            l = net.linear_layers()[i]
            h = F.linear(h, l.weight, l.bias)
            if i < len(self.layers) - 1:
                h = F.softplus(h)

    def raw(self, x):
        h = (x - self.x_mean) / self.x_std
        for i, lay in enumerate(self.layers):
            h = lay(h)
            if i < len(self.layers) - 1:
                h = F.softplus(h)
        return h

    def forward(self, x):
        out = self.raw(x)
        return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def stats(self):
        cells = sum(l.flip_stats["cells"] for l in self.layers)
        flipped = sum(l.flip_stats["flipped"] for l in self.layers)
        return {"cells": cells, "flipped": flipped, "realised_flip_rate": flipped / max(cells, 1)}
