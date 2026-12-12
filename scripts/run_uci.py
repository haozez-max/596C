"""Main UCI HAR experiments (resumable).

Every trained model is evaluated on the clean test set and on rotated copies of it
(each test window rotated by a fixed angle about a random axis; same rotations for every model).
Rows are appended to results/uci_dl.jsonl and results/uci_svm.jsonl.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from har.data import load, val_split
from har.train import metrics, svm_simple, train_dl
from har.transforms import INPUT_SPECS, rotate_np
from har import features as feat

ANGLES = [0, 15, 30, 45, 60, 90, 120, 150, 180]
HP = {"MLP": dict(epochs=20, wd=1e-2), "CNN": dict(epochs=40, wd=1e-2),
      "LSTM": dict(epochs=20, wd=1e-2), "GRU": dict(epochs=20, wd=1e-2)}
CONFIGS = [(s, "none") for s in INPUT_SPECS] + [("BGT", "rot30"), ("BGT", "rotfull")]

ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=["dl", "svm"], required=True)
ap.add_argument("--models", default="MLP,CNN,LSTM,GRU")
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()
torch.backends.cudnn.benchmark = True

D = load()
Xte_rot = {a: (D["Xte"] if a == 0 else rotate_np(D["Xte"], a, seed=2026)) for a in ANGLES}
out = Path(f"results/uci_{args.part}.jsonl")
done = set()
if out.exists():
    for line in out.open():
        r = json.loads(line); done.add((r["model"], r["input"], r["aug"], r["seed"]))

def save(row):
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")

if args.part == "dl":
    for spec, aug in CONFIGS:
        for name in args.models.split(","):
            for seed in range(args.seeds):
                if (name, spec, aug, seed) in done:
                    continue
                m, info = train_dl(name, D["Xtr"], D["ytr"], spec=spec, aug=aug, seed=seed, **HP[name])
                ev = {a: metrics(D["yte"], m.predict(Xte_rot[a])) for a in ANGLES}
                save({"model": name, "input": spec, "aug": aug, "seed": seed, **info, "eval": ev})
                print(f"{name:5s} {spec:4s} {aug:7s} s{seed}  acc {ev[0]['acc']:.4f} f1 {ev[0]['f1']:.4f}"
                      f"  @90deg {ev[90]['acc']:.4f}  ({info['train_time']:.1f}s)", flush=True)
else:
    tr, va = val_split(D["str"])
    for spec, aug in CONFIGS:
        if ("SVM", spec, aug, 0) in done:
            continue
        t0 = time.time()
        clf, info = svm_simple(D, tr, va, spec=spec, aug=aug)
        ev = {a: metrics(D["yte"], clf.predict(feat.extract(Xte_rot[a], spec))) for a in ANGLES}
        save({"model": "SVM", "input": spec, "aug": aug, "seed": 0, **info, "eval": ev})
        print(f"SVM   {spec:4s} {aug:7s}  C={info['C']}  nfeat {info['n_features']}  acc {ev[0]['acc']:.4f} "
              f"f1 {ev[0]['f1']:.4f}  @90deg {ev[90]['acc']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
