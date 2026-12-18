"""Check that everything needed is installed, and time a few small benchmarks.

    python scripts/check_env.py
"""
import os, platform, sys, time, importlib

ok = True
print(f"Python   {sys.version.split()[0]}  ({platform.system()} {platform.release()}, {platform.machine()})")
if sys.version_info < (3, 10):
    print("  !! Python 3.10 or newer is required"); ok = False
print(f"CPU      {platform.processor() or 'unknown'}  logical cores: {os.cpu_count()}")

for mod in ["numpy", "scipy", "matplotlib", "tqdm", "torch", "cma"]:
    try:
        m = importlib.import_module(mod)
        print(f"{mod:8s} {getattr(m, '__version__', '?')}")
    except ImportError:
        print(f"{mod:8s} MISSING" + ("  (optional until RQ5)" if mod == "cma" else ""))
        ok = ok and mod == "cma"

try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU      {p.name}  {p.total_memory/2**30:.1f} GB  CUDA {torch.version.cuda}")
        x = torch.randn(4096, 4096, device="cuda"); torch.cuda.synchronize()
        t = time.time()
        for _ in range(20): y = x @ x
        torch.cuda.synchronize()
        print(f"         matmul benchmark: {20*2*4096**3/(time.time()-t)/1e12:.1f} TFLOP/s (fp32)")
    else:
        print("GPU      none found by PyTorch -> training and flights will run on CPU (slower, still fine)")
        if platform.system() == "Windows":
            print("         If you have an NVIDIA GPU: update the driver, then reinstall torch with the cu126 command in setup_windows.ps1")
except Exception as e:
    print("torch check failed:", e); ok = False

try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import numpy as np
    from gcnet.dynamics import hamiltonian, costate_rhs, state_rhs, optimal_direction
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=3) + [1.5, 0, 0], 0.3 * rng.normal(size=3)]); lam = rng.normal(size=6)
    g = np.array([(hamiltonian(x + e, lam) - hamiltonian(x - e, lam)) / 2e-6 for e in np.eye(6) * 1e-6])
    err = np.abs(costate_rhs(x, lam) + g).max()
    print(f"physics  costate equations match -dH/dx to {err:.1e}" + ("" if err < 1e-6 else "  !! MISMATCH"))
    ok = ok and err < 1e-6
except Exception as e:
    print("physics self-test failed:", e); ok = False

print("\nALL GOOD" if ok else "\nSOMETHING IS MISSING (see above)")
sys.exit(0 if ok else 1)
