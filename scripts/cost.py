"""Inference cost on CPU, one window at a time (what a phone/wearable would do). Run when the machine is idle."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from har.data import load
from har.models import build, n_params
from har import features as feat
from har.train import _svm
torch.set_num_threads(1)
D = load()
X = D["Xte"][:300]
res = {}

def bench(fn, n=300):
    for i in range(20): fn(X[i:i + 1])
    t0 = time.perf_counter()
    for i in range(n): fn(X[i:i + 1])
    return (time.perf_counter() - t0) / n * 1000

for name in ["MLP", "CNN", "LSTM", "GRU"]:
    m = build(name, 9).eval()
    with torch.no_grad():
        ms = bench(lambda x: m(torch.from_numpy(x)))
    # multiply-accumulates per window, counted with a forward hook-free analytic pass via torch profiler
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as prof:
        m(torch.from_numpy(X[:1]))
    flops = sum(e.flops for e in prof.key_averages() if e.flops)
    res[name] = {"params": n_params(m), "cpu_ms_per_window": ms, "flops_profiler": flops}
    print(name, res[name], flush=True)

clf = _svm("rbf", 100).fit(feat.extract(D["Xtr"], "BGT"), D["ytr"])
ms = bench(lambda x: clf.predict(feat.extract(x, "BGT")))
nsv = int(clf[-1].support_vectors_.shape[0])
res["SVM"] = {"n_features": 225, "n_support_vectors": nsv, "stored_values": nsv * 225, "cpu_ms_per_window": ms,
              "note": "includes feature extraction"}
print("SVM simple", res["SVM"], flush=True)
clf561 = _svm("linear", 0.1).fit(D["Ftr"], D["ytr"])
ms = bench(lambda x: None) * 0
F = D["Fte"][:300]
t0 = time.perf_counter()
for i in range(300): clf561.predict(F[i:i + 1])
res["SVM561_linear"] = {"params": 561 * 6 + 6, "cpu_ms_per_window_excl_features": (time.perf_counter() - t0) / 300 * 1000,
                        "note": "561-feature extraction (MATLAB, not public as code) not included"}
print("SVM561", res["SVM561_linear"])
json.dump(res, open("results/cost.json", "w"), indent=1)
