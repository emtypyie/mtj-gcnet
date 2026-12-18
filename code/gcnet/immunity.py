"""Noise-immunity pilots (cloud, 13 Dec 2026): ways to make a net survive the RANDOM part of the
MTJ chip (device spread, read noise), judged on the full simulator (gcnet/mtj.py).

Three routes (see docs/review/2026-12-13-noise-immunity.md):

1. Per-chip calibration, done once after programming, using measurements of the chip:
   * remap(): "device-aware re-mapping". Measure every cell's conductance in both states (write P,
     read, write AP, read), then for every weight choose the integer code q' (within +-radius of the
     nominal code) whose ACTUAL bit-sliced differential value is closest to the float weight, and
     re-program the cells. No training, no extra cells; a one-off characterisation per chip.
     meas_noise models a relative conductance-measurement error.
   * bias_tune(): closed-loop fine-tune of the digital biases (and the throttle row) on the one
     programmed chip (full simulator forward, straight-through gradients through the measured
     effective weights).
2. Mixed precision: layer 2 (the precision bottleneck) gets n parallel cells per bit
   (spread and read noise / sqrt(n)), or is moved to an exact digital 8-bit MAC.
3. Spread-aware training with a fresh chip per FLIGHT (not per batch), growing sigma: see
   PerFlightSpreadPolicy + robust.flat_refine-style loop in spread_train().
"""
import copy, dataclasses, math, time
import numpy as np
import torch
import torch.nn.functional as F

from .mtj import MTJGCNet, MTJLinear, DigitalLinear
from .refine import final_state_loss
from . import robust as R


# ---------------------------------------------------------------------------------------------
def build_chip(net, cfg, x_cal, seed, calib=None, adc_range="column", l2_cells=1, digital=()):
    """One programmed chip. l2_cells: parallel cells per bit in layer 2 (sigma, read noise / sqrt(n)).
    digital: layers on an exact digital 8-bit MAC."""
    chip = MTJGCNet(net, cfg, x_cal, chip_seed=seed, calib=calib, adc_range=adc_range,
                    digital_layers=tuple(digital))
    if l2_cells > 1 and 2 not in digital:
        old = chip.layers[2]
        c2 = dataclasses.replace(cfg, device_sigma=cfg.device_sigma / math.sqrt(l2_cells),
                                 read_noise=cfg.read_noise / math.sqrt(l2_cells))
        g = torch.Generator(); g.manual_seed(77_001 * seed + 5)
        l = net.linear_layers()[2]
        with torch.no_grad():
            new = MTJLinear(l.weight.float(), l.bias.float(), c2, g, **chip.opts, dac_bits="cfg")
        new.x_scale, new.i_scale, new.dac_unsigned = old.x_scale, old.i_scale, old.dac_unsigned
        new.adc_range, new.n_reads = old.adc_range, old.n_reads
        chip.layers[2] = new
    return chip


# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def _cell_G(lay):
    """Per-cell conductance in P and AP state as the chip actually has them (from the programmed
    states and the fixed spread draw). Shapes (S, K, in, out), padding rows dropped."""
    Gc = lay.Gc[:, :, :lay.in_f, :]
    isP = lay.is_P
    gP = torch.where(isP, Gc, Gc * (1.0 + lay.tmr_T))
    gAP = gP / (1.0 + lay.tmr_T)
    return gP, gAP


@torch.no_grad()
def effective_int(lay):
    """Integer-unit effective weights the chip really computes (out, in), from its cells."""
    Gc = lay.Gc[:, :, :lay.in_f, :]
    w2 = (2.0 ** torch.arange(lay.K, dtype=Gc.dtype)).view(lay.K, 1, 1)
    d = (Gc[0] - Gc[1]) * w2
    return (lay.sign * d.sum(0) / lay.dG_nom).t()


@torch.no_grad()
def remap(chip, net, radius=3, meas_noise=0.0, gen=None, layers=(0, 1, 2, 3), target_mode="q",
          extra=0):
    """Device-aware re-mapping of every crossbar layer (differential encoding, state map 1=P).
    target "q": match the nominal integer code (right for chip-aware nets, which are co-adapted to
    their exact rounding); "float": match the float weight (right for float-trained nets).
    extra = 0: one column holds the magnitude (standard sign-magnitude); extra = M: also try
    codes where BOTH columns hold bits (p - n = q', min(p, n) <= M), which gives many more
    reachable values and a much smaller residual.
    Returns the mean |error| in LSB before and after, per layer."""
    out = []
    for i in layers:
        lay = chip.layers[i]
        if not isinstance(lay, MTJLinear):
            continue
        assert lay.cfg.encoding == "differential" and lay.sign == 1.0
        W = net.linear_layers()[i].weight.detach().float()
        target = (W / lay.s_w.view(-1, 1)).t()                     # (in, out), float integer units
        if target_mode == "q":
            target = torch.round(target).clamp(-(2 ** lay.K - 1), 2 ** lay.K - 1)
        gP, gAP = _cell_G(lay)
        if meas_noise > 0:                                         # what calibration measures
            mP = gP * (1 + meas_noise * torch.randn(gP.shape, generator=gen))
            mAP = gAP * (1 + meas_noise * torch.randn(gAP.shape, generator=gen))
        else:
            mP, mAP = gP, gAP
        K = lay.K
        qmax = 2 ** K - 1
        w2 = (2.0 ** torch.arange(K)).view(K, 1, 1)
        q0 = torch.round(target).clamp(-qmax, qmax).to(torch.int64)

        def val2(p, n, P, AP):
            """value of a (plus-column code p, minus-column code n) pair, both >= 0."""
            bp = torch.stack([(p >> k) & 1 for k in range(K)], 0).bool()           # (K, in, out)
            bn = torch.stack([(n >> k) & 1 for k in range(K)], 0).bool()
            gpos = torch.where(bp, P[0], AP[0]); gneg = torch.where(bn, P[1], AP[1])
            return ((gpos - gneg) * w2).sum(0) / lay.dG_nom, bp, bn

        def split(q, m):
            p = torch.where(q >= 0, q + m, torch.full_like(q, m))
            n = torch.where(q >= 0, torch.full_like(q, m), -q + m)
            return p, n

        p0, n0 = split(q0, 0)
        before = (val2(p0, n0, gP, gAP)[0] - target).abs().mean().item()
        best_p, best_n, best_err = None, None, None
        for m in range(0, extra + 1):          # extra > 0: both columns may hold bits ("pair" re-mapping)
            for dq in range(-radius, radius + 1):
                p, n = split((q0 + dq).clamp(-qmax, qmax), m)
                ok = (p <= qmax) & (n <= qmax)
                p, n = p.clamp(max=qmax), n.clamp(max=qmax)
                v, _, _ = val2(p, n, mP, mAP)
                err = torch.where(ok, (v - target).abs(), torch.full_like(v, float("inf")))
                if best_err is None:
                    best_p, best_n, best_err = p.clone(), n.clone(), err
                else:
                    msk = err < best_err
                    best_p = torch.where(msk, p, best_p); best_n = torch.where(msk, n, best_n)
                    best_err = torch.where(msk, err, best_err)
        v, pos, neg = val2(best_p, best_n, gP, gAP)
        after = (v - target).abs().mean().item()
        isP = torch.stack([pos, neg], 0)
        Gnew = torch.where(isP, gP, gAP)
        if lay.pad:
            Gnew = F.pad(Gnew, (0, 0, 0, lay.pad))
        lay.Gc = Gnew.contiguous()
        lay.is_P = isP
        lay._Gm = None
        out.append((i, before, after))
    return out


# ---------------------------------------------------------------------------------------------
class ChipBiasPolicy(torch.nn.Module):
    """Full-simulator forward on one fixed chip; trainable digital biases (and throttle row of the
    output layer for MarginNet). Gradient: straight-through via the chip's measured effective
    weights (effective_int * s_w), i.e. y = y_hw + (f(h; W_eff, b) - f(h; W_eff, b).detach())."""

    def __init__(self, chip, net):
        super().__init__()
        self.chip, self.net = chip, net
        self.b = torch.nn.ParameterList([torch.nn.Parameter(l.bias.detach().clone().float())
                                         for l in net.linear_layers()])
        self.W = []
        for lay, l in zip(chip.layers, net.linear_layers()):
            if isinstance(lay, MTJLinear):
                self.W.append(effective_int(lay) * lay.s_w.view(-1, 1))
            else:
                self.W.append(lay.Wq.clone())

    def raw(self, x):
        h = (x - self.chip.x_mean) / self.chip.x_std
        n = len(self.chip.layers)
        for i, lay in enumerate(self.chip.layers):
            with torch.no_grad():
                y_hw = lay(h.detach()) - lay.bias
            y_soft = F.linear(h, self.W[i])
            y = y_hw + (y_soft - y_soft.detach()) + self.b[i]
            h = F.softplus(y) if i < n - 1 else y
        return h

    def __call__(self, x, tgo=None):
        return R.head(self.net, self.raw(x))


def bias_tune(chip, net, X, T, iters=30, lr=1e-4, batch=64, seed=0, log=None):
    """Closed-loop Adam on the digital biases of one programmed chip. Returns the policy."""
    pol = ChipBiasPolicy(chip, net)
    opt = torch.optim.Adam(pol.b.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    best, best_b = None, None
    for it in range(iters):
        j = torch.as_tensor(rng.choice(len(T), size=min(batch, len(T)), replace=False))
        loss = final_state_loss(R.fly_tv(pol, X[j], T[j], 0.05, 0.05)["x_final"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(pol.b.parameters()), 1.0)
        opt.step()
        if best is None or loss.item() < best:
            best, best_b = loss.item(), [b.detach().clone() for b in pol.b]
        if log and (it % 10 == 0 or it == iters - 1):
            log(f"    bias-tune it {it} loss {loss.item():.3e}")
    with torch.no_grad():
        for b, bb in zip(pol.b, best_b):
            b.copy_(bb)
    return pol


# ---------------------------------------------------------------------------------------------
class PerFlightSpreadPolicy:
    """Differentiable fast stand-in of an 8-bit differential bit-sliced chip with device spread,
    a DIFFERENT chip for every flight (bmm). Effective weight = s_w * sum_k 2^k (G+_k - G-_k)/dG,
    G = G_nom(state) * exp(-sigma z) (same formula as hw_refine.ChipAwareGCNet._weight).
    STE: forward uses the chip's effective weights, gradient goes to the float weights."""

    def __init__(self, net, B, sigma, gen, bits=8, tmr=1.5, l2_cells=1):
        self.net = net
        K = bits - 1
        qmax = 2 ** K - 1
        gP, gAP = 1.0, 1.0 / (1.0 + tmr)
        dG = gP - gAP
        w2 = (2.0 ** torch.arange(K)).view(1, 1, K, 1, 1)
        self.W, self.b = [], []
        for i, l in enumerate(net.linear_layers()):
            W = l.weight
            s_w = W.detach().abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
            q = torch.clamp(torch.round(W.detach() / s_w), -qmax, qmax).to(torch.int64)
            with torch.no_grad():
                mags = torch.stack([q.clamp_min(0), (-q).clamp_min(0)], 0)
                bitsT = torch.stack([(mags >> k) & 1 for k in range(K)], 1).float()   # (2, K, out, in)
                g = (bitsT * dG + gAP).unsqueeze(0).expand((B,) + bitsT.shape)
                if sigma > 0:
                    s = sigma / math.sqrt(l2_cells) if i == 2 else sigma
                    g = g * torch.exp(-s * torch.randn(g.shape, generator=gen))
                q_eff = ((g[:, 0] - g[:, 1]) * w2[:, 0]).sum(1) / dG                   # (B, out, in)
                Weff = q_eff * s_w.unsqueeze(0)
            self.W.append(W.unsqueeze(0) + (Weff - W.unsqueeze(0)).detach())
            self.b.append(l.bias)

    def __call__(self, x, tgo=None):
        h = (x - self.net.x_mean) / self.net.x_std
        n = len(self.W)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.bmm(W, h.unsqueeze(2)).squeeze(2) + b
            if i < n - 1:
                h = F.softplus(h)
        return R.head(self.net, h)


def spread_train(net, X, T, Xv, Tv, sigmas, steps_per, lr=3e-6, batch=48, throttle_lr=1e-4,
                 seed=0, val_sigma=None, log=print):
    """Curriculum over sigmas (fresh chip per flight every step). Keeps the best by validation
    % arrived (< 300k km) on per-flight chips at val_sigma (default: the current sigma)."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = copy.deepcopy(net).float().train()
    params = list(net.parameters())
    last = net.linear_layers()[-1]
    use_t = throttle_lr > 0 and R.is_margin(net)
    opt = torch.optim.Adam(params, lr=lr)
    opt_t = torch.optim.Adam([last.weight, last.bias], lr=throttle_lr) if use_t else None
    hist = []
    t0 = time.time()
    best_state, best = None, -1.0
    for si, sigma in enumerate(sigmas):
        vs = sigma if val_sigma is None else val_sigma
        for it in range(steps_per):
            j = torch.as_tensor(rng.choice(len(T), size=batch, replace=False))
            pol = PerFlightSpreadPolicy(net, batch, sigma, gen)
            loss = final_state_loss(R.fly_tv(pol, X[j], T[j], 0.05, 0.05)["x_final"])
            opt.zero_grad(set_to_none=True)
            if opt_t: opt_t.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if use_t:
                gw, gb = last.weight.grad[3].clone(), last.bias.grad[3].clone()
                last.weight.grad[3].zero_(); last.bias.grad[3].zero_()
                opt.step()
                last.weight.grad.zero_(); last.bias.grad.zero_()
                last.weight.grad[3].copy_(gw); last.bias.grad[3].copy_(gb)
                opt_t.step()
            else:
                opt.step()
        with torch.no_grad():
            g = torch.Generator().manual_seed(999)
            s = R.stats(R.fly_tv(PerFlightSpreadPolicy(net, len(Xv), vs, g), Xv, Tv))
        hist.append((sigma, s["median_km"], s["pct_arrived"], time.time() - t0))
        log(f"  sigma {sigma:.3g}: {steps_per} steps, val (per-flight chips sigma {vs:.3g}) median "
            f"{s['median_km']:.4g} km, {s['pct_under_710k']:.1f}% < 300k | {time.time()-t0:.0f}s")
        if s["pct_arrived"] >= best:
            best, best_state = s["pct_arrived"], copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.eval()
    return net, hist


# ---------------------------------------------------------------------------------------------
class _ChipCodes:
    """Measured cells of one crossbar layer -> effective integer value of any sign-magnitude code."""

    def __init__(self, lay, meas_noise=0.0, gen=None):
        gP, gAP = _cell_G(lay)
        if meas_noise > 0:
            gP = gP * (1 + meas_noise * torch.randn(gP.shape, generator=gen))
            gAP = gAP * (1 + meas_noise * torch.randn(gAP.shape, generator=gen))
        self.gP, self.gAP = gP.transpose(2, 3), gAP.transpose(2, 3)     # (S, K, out, in)
        self.K, self.dG = lay.K, lay.dG_nom
        self.qmax = 2 ** lay.K - 1
        self.w2 = (2.0 ** torch.arange(lay.K)).view(lay.K, 1, 1)

    @torch.no_grad()
    def value(self, q):
        """q: (out, in) int64 codes -> effective integer values (out, in) on this chip."""
        mag = q.abs()
        bits = torch.stack([(mag >> k) & 1 for k in range(self.K)], 0).bool()
        pos = (q > 0).unsqueeze(0) & bits
        neg = (q < 0).unsqueeze(0) & bits
        gpos = torch.where(pos, self.gP[0], self.gAP[0]); gneg = torch.where(neg, self.gP[1], self.gAP[1])
        return ((gpos - gneg) * self.w2).sum(0) / self.dG


@torch.no_grad()
def program_codes(lay, q):
    """Re-program a crossbar layer with integer codes q (out, in), sign-magnitude."""
    gP, gAP = _cell_G(lay)
    K = lay.K
    mag = q.abs().t()
    bits = torch.stack([(mag >> k) & 1 for k in range(K)], 0).bool()            # (K, in, out)
    pos = (q.t() > 0).unsqueeze(0) & bits
    neg = (q.t() < 0).unsqueeze(0) & bits
    isP = torch.stack([pos, neg], 0)
    G = torch.where(isP, gP, gAP)
    if lay.pad:
        G = F.pad(G, (0, 0, 0, lay.pad))
    lay.Gc = G.contiguous(); lay.is_P = isP; lay._Gm = None


class _ExactChipPolicy:
    """Forward = full simulator (DAC, ADC, row groups; read noise as configured) on the chip
    re-programmed with the CURRENT codes; backward = straight-through via the chip's effective
    weights. Lets the per-chip fine-tune see DAC/ADC rounding too."""

    def __init__(self, chip, net, lins, codes, s_w, Wste):
        self.chip, self.net, self.lins, self.W = chip, net, lins, Wste
        with torch.no_grad():
            for lay, l, c, s in zip(chip.layers, lins, codes, s_w):
                q = torch.clamp(torch.round(l.weight / s), -c.qmax, c.qmax).to(torch.int64)
                program_codes(lay, q)

    def __call__(self, x, tgo=None):
        h = (x - self.chip.x_mean) / self.chip.x_std
        n = len(self.lins)
        for i, (lay, l) in enumerate(zip(self.chip.layers, self.lins)):
            with torch.no_grad():
                y_hw = lay(h.detach()) - lay.bias
            y_soft = F.linear(h, self.W[i])
            y = y_hw + (y_soft - y_soft.detach()) + l.bias
            h = F.softplus(y) if i < n - 1 else y
        return R.head(self.net, h)


def chip_finetune(chip, net, X, T, iters=150, lr=3e-6, batch=64, meas_noise=0.0, seed=0, log=None,
                  throttle_lr=1e-4, lr_end=None, exact=False):
    """Per-chip chip-aware refinement: after programming, measure every cell (both states), then
    refine the latent weights + biases with the forward pass using THIS chip's effective weights
    for the current codes (straight-through), and re-program the final codes. Digital per-column
    scales s_w stay fixed. Returns the re-programmed chip (biases updated)."""
    net = copy.deepcopy(net).float().train()
    lins = net.linear_layers()
    gen = torch.Generator().manual_seed(seed)
    codes = [_ChipCodes(lay, meas_noise, gen) for lay in chip.layers]
    s_w = [lay.s_w.view(-1, 1).clone() for lay in chip.layers]
    params = list(net.parameters())
    last = lins[-1]
    use_t = throttle_lr > 0 and R.is_margin(net)
    opt = torch.optim.Adam(params, lr=lr)
    opt_t = torch.optim.Adam([last.weight, last.bias], lr=throttle_lr) if use_t else None
    rng = np.random.default_rng(seed)

    def weights():
        out = []
        for l, c, s in zip(lins, codes, s_w):
            q = torch.clamp(torch.round(l.weight.detach() / s), -c.qmax, c.qmax).to(torch.int64)
            out.append(l.weight + (c.value(q) * s - l.weight).detach())
        return out

    Xv, Tv, X, T = X[-100:], T[-100:], X[:-100], T[:-100]      # last 100 starts = validation

    def validate():
        with torch.no_grad():
            pol = _ExactChipPolicy(chip, net, lins, codes, s_w, weights()) if exact else \
                R.NoisyPolicy(net, len(Xv), 0.0, gen, weights=weights())
            return R.stats(R.fly_tv(pol, Xv, Tv))["median_km"]

    best, best_state = validate(), copy.deepcopy(net.state_dict())
    for it in range(iters):
        if lr_end is not None:                          # cosine decay lr -> lr_end
            f_ = 0.5 * (1 + math.cos(math.pi * it / max(1, iters - 1)))
            for pg in opt.param_groups:
                pg["lr"] = lr_end + (lr - lr_end) * f_
        j = torch.as_tensor(rng.choice(len(T), size=min(batch, len(T)), replace=False))
        if exact:
            pol = _ExactChipPolicy(chip, net, lins, codes, s_w, weights())
        else:
            pol = R.NoisyPolicy(net, len(j), 0.0, gen, weights=weights())
        loss = final_state_loss(R.fly_tv(pol, X[j], T[j], 0.05, 0.05)["x_final"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if use_t:
            gw, gb = last.weight.grad[3].clone(), last.bias.grad[3].clone()
            last.weight.grad[3].zero_(); last.bias.grad[3].zero_()
            opt.step()
            last.weight.grad.zero_(); last.bias.grad.zero_()
            last.weight.grad[3].copy_(gw); last.bias.grad[3].copy_(gb)
            opt_t.step()
        else:
            opt.step()
        if (it + 1) % 25 == 0 or it == iters - 1:
            v = validate()
            if v < best:
                best, best_state = v, copy.deepcopy(net.state_dict())
            if log:
                log(f"    chip fine-tune it {it + 1} loss {loss.item():.3e} val median {v:.4g} km (best {best:.4g})")
    net.load_state_dict(best_state)
    with torch.no_grad():
        for lay, l, c, s in zip(chip.layers, lins, codes, s_w):
            q = torch.clamp(torch.round(l.weight / s), -c.qmax, c.qmax).to(torch.int64)
            program_codes(lay, q)
            lay.bias = l.bias.detach().clone()
    return chip
