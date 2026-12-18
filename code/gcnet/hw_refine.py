"""Chip-aware Neural-ODE refinement. Two stand-ins: "exact" (default, ExactChipGCNet: forward
through the full gcnet/mtj.py simulator, straight-through gradients) and "fast" (ChipAwareGCNet,
described below; misses ADC rounding and read noise, which the pilot showed DO matter).

 (mema chose this on 12 Dec 2026, after the MTJ pilot showed the
float-refined net needs ~14-bit weights; see docs/review/2026-12-12-mtj-layer-pilot.md).

Same loss and flights as gcnet/refine.py (final-state error after a closed-loop zoh flight,
back-propagated through RK4), but the network is flown through a differentiable stand-in for the
MTJ chip of gcnet/mtj.py:

* weights: per-output-column signed fake-quantisation to weight_bits (straight-through estimator,
  STE: the forward uses the rounded weight, the gradient goes to the float "latent" weight);
* device spread: every training step draws a NEW chip. Its effective weights are computed exactly
  from the bit-sliced differential cells: W_eff = s_w * sum_k 2^k (G+_k - G-_k) / dG_nom, with
  G = G_nom(state) * exp(sigma z). So the net learns to fly well on any chip, not one chip;
* DAC: inputs fake-quantised with the same signed (first layer) / unipolar (hidden) DAC as mtj.py,
  ranges re-calibrated from the float activations every `recal_every` steps (STE);
* optional symmetric bit-flip write errors on the cells (train_wer), off by default.

Not in the stand-in (they are input-dependent and costly): per-group ADC rounding, read noise,
row grouping. They were the smaller errors in the pilot (ADC 9 bits: 4e-3, read noise 1%: 1.4e-2
open-loop). The trained net is always judged on the full simulator (scripts/14_mtj_sweep.py).

The saved checkpoint is a plain GCNet state_dict of the latent float weights. Re-quantising them
with the same per-column rule gives exactly the integer weights the stand-in used.
"""
import copy, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .closed_loop import fly, fly_diff, summarise
from .refine import final_state_loss
from .mtj import MTJGCNet


def ste(x, x_hard):
    return x + (x_hard - x).detach()


class ExactChipGCNet(nn.Module):
    """Forward = the FULL simulator of gcnet/mtj.py (bit slices, device spread, DAC, row groups,
    per-group ADC, read noise, write errors) on the current weights; backward = straight-through
    gradient of the 8-bit fake-quantised float net. One chip per draw()."""

    def __init__(self, net, mtj_cfg, x_cal, recal_every=20, chip_kw=None):
        super().__init__()
        self.net, self.cfg, self.x_cal = net, mtj_cfg, x_cal
        self.chip_kw = chip_kw or {}
        self.calib, self.recal_every, self._n = None, recal_every, 0
        self.chip = None

    def calibrate(self, x_cal=None):
        self.calib = None

    def draw(self, seed):
        if self.calib is None or (self.recal_every and self._n % self.recal_every == 0):
            self.calib = None
        with torch.no_grad():
            self.chip = MTJGCNet(self.net, self.cfg, self.x_cal, chip_seed=int(seed) % (2 ** 31),
                                 calib=self.calib, **self.chip_kw)
        self.calib = self.chip.calibration()
        self._n += 1
        B = self.cfg.weight_bits
        qmax = 2 ** (B - 1) - 1
        self._W = []
        for l in self.net.linear_layers():
            s_w = l.weight.detach().abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
            self._W.append(ste(l.weight, torch.clamp(torch.round(l.weight.detach() / s_w), -qmax, qmax) * s_w))

    def forward(self, x):
        h = (x - self.net.x_mean) / self.net.x_std
        lins = self.net.linear_layers()
        for i, (l, lay) in enumerate(zip(lins, self.chip.layers)):
            y_soft = F.linear(h, self._W[i], l.bias)
            with torch.no_grad():
                y_hw = lay(h.detach())
            h = y_soft + (y_hw - y_soft).detach()          # hardware value, float gradient
            if i < len(lins) - 1:
                h = F.softplus(h)
        if getattr(self.net, "saturating", False):        # MarginNet: raw 4-output -> head (throttle)
            return self.net.head(h)
        return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class ChipAwareGCNet(nn.Module):
    """Wraps a GCNet; forward() = the net as it would run on a freshly drawn MTJ chip."""

    def __init__(self, net, weight_bits=8, dac_bits=7, dac_bits_first="same", tmr=1.5,
                 device_sigma=0.05, train_wer=0.0, clip_percentile=99.9):
        super().__init__()
        self.net = net
        self.B, self.tmr, self.sigma, self.wer = weight_bits, tmr, device_sigma, train_wer
        self.dac = [dac_bits if (i > 0 or dac_bits_first == "same") else dac_bits_first
                    for i in range(len(net.linear_layers()))]
        self.pct = clip_percentile / 100.0
        self.x_scale = [None] * len(self.dac)
        self.unsigned = [i > 0 for i in range(len(self.dac))]      # softplus outputs >= 0
        self.gen = torch.Generator(device=net.x_mean.device)
        self._W = None                 # effective weights of the current chip, set by draw()
        gP, gAP = 1.0, 1.0 / (1.0 + tmr)                            # relative to 1/R_P
        self.gP, self.gAP, self.dG = gP, gAP, gP - gAP

    # -- calibration ---------------------------------------------------------------------
    @torch.no_grad()
    def calibrate(self, x_cal):
        h = (x_cal - self.net.x_mean) / self.net.x_std
        lins = self.net.linear_layers()
        for i, l in enumerate(lins):
            if self.dac[i] is not None:
                a = h.abs().flatten()
                a = a[torch.randperm(len(a), device=a.device)[:200_000]]
                r = torch.quantile(a.float(), self.pct).item()
                lv = (2 ** self.dac[i] - 1) if self.unsigned[i] else (2 ** (self.dac[i] - 1) - 1)
                self.x_scale[i] = max(r, 1e-12) / lv
            h = F.linear(h, l.weight, l.bias)
            if i < len(lins) - 1:
                h = F.softplus(h)

    # -- pieces ---------------------------------------------------------------------------
    def _dac(self, i, h):
        if self.dac[i] is None:
            return h
        s = self.x_scale[i]
        if self.unsigned[i]:
            hq = torch.clamp(torch.round(h / s), 0, 2 ** self.dac[i] - 1) * s
        else:
            n = 2 ** (self.dac[i] - 1) - 1
            hq = torch.clamp(torch.round(h / s), -n, n) * s
        return ste(h, hq)

    def _weight(self, W, gen):
        qmax = 2 ** (self.B - 1) - 1
        s_w = W.detach().abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
        q = torch.clamp(torch.round(W.detach() / s_w), -qmax, qmax)
        if self.sigma <= 0 and self.wer <= 0:
            return ste(W, q * s_w)
        with torch.no_grad():
            qi = q.to(torch.int64)
            K = self.B - 1
            mags = torch.stack([qi.clamp_min(0), (-qi).clamp_min(0)], 0)             # (2, out, in)
            bits = torch.stack([(mags >> k) & 1 for k in range(K)], 1).bool()       # (2, K, out, in)
            if self.wer > 0:
                flip = torch.rand(bits.shape, generator=gen, device=W.device) < self.wer
                bits = bits ^ flip
            g = bits.to(W.dtype) * self.dG + self.gAP
            if self.sigma > 0:
                g = g * torch.exp(-self.sigma * torch.randn(g.shape, generator=gen, device=W.device))
            w2 = (2.0 ** torch.arange(K, device=W.device, dtype=W.dtype)).view(1, K, 1, 1)
            q_eff = ((g[0] - g[1]) * w2[0]).sum(0) / self.dG                        # (out, in)
        return ste(W, q_eff * s_w)

    def draw(self, seed):
        """Draw one chip (fixed for a whole batch of flights). Call inside the autograd context of
        the step, so the STE gradient reaches the latent weights."""
        self.gen.manual_seed(int(seed))
        self._W = [self._weight(l.weight, self.gen) for l in self.net.linear_layers()]

    def forward(self, x):
        h = (x - self.net.x_mean) / self.net.x_std
        lins = self.net.linear_layers()
        for i, l in enumerate(lins):
            h = F.linear(self._dac(i, h), self._W[i], l.bias)
            if i < len(lins) - 1:
                h = F.softplus(h)
        if getattr(self.net, "saturating", False):        # MarginNet: raw 4-output -> head (throttle)
            return self.net.head(h)
        return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def hw_refine(net, x0_pool, T_pool, x_cal, a, log=print, live=None):
    """a: argparse namespace from scripts/15_hw_refine.py. Returns (best GCNet, history array)."""
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = net.x_mean.device
    if a.standin == "exact":
        import dataclasses
        from .config import MTJConfig
        mcfg = dataclasses.replace(MTJConfig(), weight_bits=a.weight_bits, dac_bits=a.dac_bits, tmr=a.tmr,
                                   device_sigma=a.device_sigma, adc_bits=a.adc_bits, read_noise=a.read_noise,
                                   rows_per_read=a.rows, wer_mean=a.train_wer)
        chip_kw = dict(n_reads=a.n_reads, adc_range=a.adc_range,
                       digital_layers=() if a.digital == "none" else tuple(int(i) for i in a.digital.split(",")))
        chip = ExactChipGCNet(net, mcfg, x_cal, a.recal_every, chip_kw)
        log(f"exact stand-in: {mcfg}")
    else:
        chip = ChipAwareGCNet(net, a.weight_bits, a.dac_bits, a.dac_first, a.tmr, a.device_sigma,
                              a.train_wer)
        chip.calibrate(x_cal)
    idx = rng.permutation(len(T_pool))
    vi, ti = idx[:a.n_val], idx[a.n_val:]
    X = torch.as_tensor(x0_pool, device=dev, dtype=torch.float32)
    T = torch.as_tensor(T_pool, device=dev, dtype=torch.float32)
    Xv, Tv = X[vi], T[vi]
    kw = dict(dt=a.dt, mode="zoh", control_dt=a.control_dt)

    @torch.no_grad()
    def validate():
        """Mean over val_chips fixed chips (same seeds every time) of the stand-in."""
        ss = []
        for c in range(a.val_chips):
            chip.draw(1000 + c)
            ss.append(summarise(fly(chip, Xv, Tv, **kw)))
        return {k: float(np.mean([s[k] for s in ss])) for k in ("pos_err_km_mean", "pos_err_km_median",
                                                                 "vel_err_ms_mean")}

    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay) if a.weight_decay > 0 \
        else torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=a.patience)
    s0 = validate()
    log(f"before: chip val pos mean {s0['pos_err_km_mean']:.4g} km, median {s0['pos_err_km_median']:.4g} km, "
        f"vel mean {s0['vel_err_ms_mean']:.4g} m/s")
    best, best_state = s0["pos_err_km_mean"], copy.deepcopy(net.state_dict())
    hist = [(0, float("nan"), s0["pos_err_km_mean"], s0["pos_err_km_median"], s0["vel_err_ms_mean"], a.lr, 0.0)]
    t0 = time.time()
    for it in range(1, a.iterations + 1):
        if a.standin == "fast" and a.recal_every and it % a.recal_every == 0:
            chip.calibrate(x_cal)
        j = torch.as_tensor(rng.choice(ti, size=min(a.batch_flights, len(ti)), replace=False), device=dev)
        chip.draw(rng.integers(2 ** 31))          # a new chip every step
        loss = final_state_loss(fly_diff(chip, X[j], T[j], **kw)["x_final"])
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            log(f"iter {it}: non-finite loss, skipped"); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
        opt.step()
        is_val = it % a.val_every == 0 or it == a.iterations
        if live is not None and not is_val:
            live(it, net, {"loss": loss.item()})
        if is_val:
            s = validate()
            sched.step(s["pos_err_km_mean"])
            lr = opt.param_groups[0]["lr"]
            if live is not None:
                live(it, net, {"loss": loss.item(), "val_pos_km_mean": s["pos_err_km_mean"],
                               "val_pos_km_median": s["pos_err_km_median"]}, force=True)
            hist.append((it, loss.item(), s["pos_err_km_mean"], s["pos_err_km_median"], s["vel_err_ms_mean"],
                         lr, time.time() - t0))
            log(f"iter {it:5d} loss {loss.item():.3e} | chip val mean {s['pos_err_km_mean']:.4g} km "
                f"median {s['pos_err_km_median']:.4g} km | vel {s['vel_err_ms_mean']:.4g} m/s | lr {lr:.1e} "
                f"| {time.time() - t0:.0f}s")
            if s["pos_err_km_mean"] < best:
                best, best_state = s["pos_err_km_mean"], copy.deepcopy(net.state_dict())
            if lr < a.min_lr:
                log("learning rate exhausted, stopping"); break
    net.load_state_dict(best_state)
    net.eval()
    return net, np.array(hist)
