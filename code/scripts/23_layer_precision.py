"""Per-layer precision check (robustness pilots, 13 Dec 2026): which crossbar layer needs the bits?
ref: one layer at 8/10/12-bit fake-quant, the others float. hw_w8 (chip-aware 8-bit net): all layers
8-bit except one layer at 10/12 bits. 200 held-out ZOH flights, dt 0.01. Run from code/:
    python scripts/23_layer_precision.py   (output: docs/review/artifacts/2026-12-13-robustness/layer_sensitivity.txt)
"""
import copy, torch, numpy as np
import _common  # noqa: F401  (sets sys.path)
from gcnet.model import GCNet; from gcnet import robust as R
torch.set_num_threads(1)
ev=np.load("runs/cloud_t100/data_eval.npz"); X=torch.tensor(ev["x_start"][:200],dtype=torch.float32);T=torch.tensor(ev["T64"][:200],dtype=torch.float32)
for name,p in [("ref","checkpoints/gcnet_big_refined2.pt"),("hw_w8","runs/cloud_t100/hw_w8.pt")]:
    net=GCNet(); net.load_state_dict(torch.load(p,map_location="cpu")["state_dict"]); net.eval()
    q=R.fake_quant(net,8)
    for bits in [8,10,12]:
        qb=R.fake_quant(net,bits)
        for L in range(4):
            m=copy.deepcopy(q if name=="hw_w8" else net)   # hw_w8: start from its 8-bit weights, give layer L float/higher bits
            with torch.no_grad():
                src = (net if name=="hw_w8" else qb).linear_layers()[L].weight
                if name=="hw_w8": src=qb.linear_layers()[L].weight
                m.linear_layers()[L].weight.copy_(src)
            with torch.no_grad(): s=R.stats(R.fly_tv(R.plain_policy(m),X,T))
            print(name, "only layer",L,"at",bits,"bits" if name=="ref" else "bits (others 8-bit)", f"median {s['median_km']:.3g} km, {s['pct_under_710k']:.0f}% <710k", flush=True)
