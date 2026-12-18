import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)
RUNS = os.path.join(CODE, "runs")


def run_dir(name):
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    return d


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


class Timer:
    def __init__(self, label):
        self.label = label
    def __enter__(self):
        self.t = time.time(); return self
    def __exit__(self, *a):
        self.s = time.time() - self.t
        print(f"[time] {self.label}: {self.s:.1f} s")
