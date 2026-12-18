"""Run the whole ideal baseline in one go: steps 2-4, plus step 5 (refinement) with --refine.

    python scripts/run_baseline.py --run baseline              # full size (study plan)
    python scripts/run_baseline.py --run baseline --refine     # ... then refine and fly the refined net
    python scripts/run_baseline.py --run quick --quick         # 5-minute smoke test (add --refine to test step 5)
"""
import argparse, subprocess, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--quick", action="store_true", help="tiny sizes, to check the pipeline works")
    ap.add_argument("--workers", default=None)
    ap.add_argument("--refine", action="store_true", help="also run step 5 and fly the refined network")
    a = ap.parse_args()
    py = sys.executable
    w = ["--workers", a.workers] if a.workers else []
    if a.quick:
        steps = [["02_generate_data.py", "--n-train", "400", "--n-eval", "100"] + w,
                 ["03_train.py", "--epochs", "20", "--batch-size", "1024"],
                 ["04_fly.py", "--n", "100", "--mode", "zoh"]]
    else:
        steps = [["02_generate_data.py"] + w, ["03_train.py"],
                 ["04_fly.py", "--mode", "continuous"], ["04_fly.py", "--mode", "zoh"]]
    if a.refine:
        steps += ([["05_refine.py", "--iterations", "10", "--val-every", "5", "--n-val", "50",
                    "--batch-flights", "32"],
                   ["04_fly.py", "--n", "100", "--mode", "zoh", "--model", "gcnet_refined.pt"]]
                  if a.quick else
                  [["05_refine.py"], ["04_fly.py", "--mode", "zoh", "--model", "gcnet_refined.pt"]])
    for s in steps:
        cmd = [py, os.path.join(HERE, s[0]), "--run", a.run] + s[1:]
        print("\n>>>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print(f"\nDone. Results in code/runs/{a.run}/")
