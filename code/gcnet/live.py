"""Live snapshots for watching training (viewer: scripts/13_live_view.py).

Training code calls a LiveWriter every step; every `every` steps it writes the CURRENT weights
(not the best ones, so you see the hit-and-try) to runs/<run>/live/latest.pt and appends the
metrics to runs/<run>/live/metrics.jsonl. Writing is atomic (temp file + os.replace), so the
viewer never reads a half-written file. With every <= 0 it does nothing (zero overhead).
"""
import json
import os
import time

import torch


class LiveWriter:
    def __init__(self, run_dir, stage, every=0, keep=False):
        self.every = int(every or 0)
        self.keep = bool(keep)
        self.stage = stage
        self.dir = os.path.join(run_dir, "live")
        if self.every > 0:
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"event": "start", "stage": stage, "time": time.time()}) + "\n")

    @property
    def enabled(self):
        return self.every > 0

    def __call__(self, step, model, metrics=None, force=False):
        """model: an nn.Module, or a callable returning one (only called when a snapshot is due)."""
        if self.every <= 0 or (not force and step % self.every):
            return
        m = model() if callable(model) and not isinstance(model, torch.nn.Module) else model
        sd = {k: v.detach().float().cpu() for k, v in m.state_dict().items()}
        rec = {"stage": self.stage, "step": int(step), "time": time.time(),
               "metrics": {k: float(v) for k, v in (metrics or {}).items()}}
        tmp = os.path.join(self.dir, "latest.tmp")
        torch.save({"state_dict": sd, **rec}, tmp)
        for _ in range(20):                      # Windows: the viewer may hold the file briefly
            try:
                os.replace(tmp, os.path.join(self.dir, "latest.pt"))
                break
            except PermissionError:
                time.sleep(0.05)
        if self.keep:                            # full history for 13_live_view.py --render-history
            os.makedirs(os.path.join(self.dir, "snaps"), exist_ok=True)
            torch.save({"state_dict": sd, **rec},
                       os.path.join(self.dir, "snaps", f"{rec['time']:.3f}_{self.stage}_{step:07d}.pt"))
        with open(os.path.join(self.dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
