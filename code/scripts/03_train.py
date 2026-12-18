"""Step 3: train the ideal 3x128 softplus G&CNET with the cosine loss (GPU if available).

    python scripts/03_train.py --run baseline --epochs 500
Output: runs/<run>/gcnet_ideal.pt, train_history.csv, train_summary.json
"""
import argparse, os, time
import numpy as np
import torch
from _common import run_dir, save_json, Timer
from gcnet.config import TrainConfig
from gcnet.live import LiveWriter
from gcnet.train import train, pick_device
from gcnet.model import cosine_loss, count_parameters

if __name__ == "__main__":
    c = TrainConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--epochs", type=int, default=c.epochs)
    ap.add_argument("--batch-size", type=int, default=c.batch_size)
    ap.add_argument("--lr", type=float, default=c.lr)
    ap.add_argument("--live-keep", action="store_true",
                    help="also keep every snapshot in live/snaps/ for a full-history time-lapse")
    ap.add_argument("--live-every", type=int, default=0,
                    help="write a live snapshot every N steps for scripts/13_live_view.py (0 = off)")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    a = ap.parse_args()
    c.epochs, c.batch_size, c.lr = a.epochs, a.batch_size, a.lr
    out = run_dir(a.run)
    tr = np.load(os.path.join(out, "data_train.npz"))
    X = tr["states"].reshape(-1, 6); Y = tr["dirs"].reshape(-1, 3)
    dev = torch.device(a.device) if a.device else pick_device()
    with Timer("training") as t:
        model, hist = train(X, Y, c, device=dev, live=LiveWriter(out, "bc", a.live_every, a.live_keep))
    ev = np.load(os.path.join(out, "data_eval.npz"))
    with torch.no_grad():
        Xe = torch.as_tensor(ev["states"].reshape(-1, 6), device=dev)
        Ye = torch.as_tensor(ev["dirs"].reshape(-1, 3), device=dev)
        eval_loss = cosine_loss(model(Xe), Ye).item()
    torch.save({"state_dict": model.state_dict(), "config": vars(c)}, os.path.join(out, "gcnet_ideal.pt"))
    np.savetxt(os.path.join(out, "train_history.csv"), hist, delimiter=",",
               header="epoch,train_loss,val_loss,lr,seconds", comments="")
    s = dict(params=count_parameters(model), device=str(dev), epochs_run=len(hist),
             seconds=t.s, best_val_loss=float(hist[:, 2].min()), eval_open_loop_loss=eval_loss,
             n_pairs=int(len(X)))
    save_json(os.path.join(out, "train_summary.json"), s)
    print(s)
