"""PAMAP2 placement experiment (resumable).

Train on one sensor placement (hand / chest / ankle) or on all three pooled, test on every placement,
always on held-out subjects (3 subject-grouped folds). Same six activities as UCI HAR.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from har import pamap2, features as feat
from har.train import metrics, train_dl, _svm

HP = {"MLP": dict(epochs=20, wd=1e-2), "CNN": dict(epochs=40, wd=1e-2),
      "LSTM": dict(epochs=20, wd=1e-2), "GRU": dict(epochs=20, wd=1e-2)}
PLACES = ["hand", "chest", "ankle"]
TRAIN_ON = PLACES + ["all"]
INPUTS = ["BGT", "INV"]

ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=["dl", "svm"], required=True)
args = ap.parse_args()
torch.backends.cudnn.benchmark = True

D = pamap2.load()
subj = np.unique(D["s"])
folds = [subj[i::3] for i in range(3)]  # deterministic subject groups
out = Path(f"results/pamap2_{args.part}.jsonl")
done = set()
if out.exists():
    for line in out.open():
        r = json.loads(line); done.add((r["model"], r["input"], r["train_on"], r["fold"]))

def train_set(place, mask):
    if place == "all":
        return np.concatenate([D[p][mask] for p in PLACES]), np.concatenate([D["y"][mask]] * 3)
    return D[place][mask], D["y"][mask]

models = ["MLP", "CNN", "LSTM", "GRU"] if args.part == "dl" else ["SVM"]
for spec in INPUTS:
    for place in TRAIN_ON:
        for name in models:
            for k, test_subj in enumerate(folds):
                if (name, spec, place, k) in done:
                    continue
                te = np.isin(D["s"], test_subj)
                Xtr, ytr = train_set(place, ~te)
                if name == "SVM":
                    clf = _svm("rbf", 10).fit(feat.extract(Xtr, spec), ytr)
                    pred = lambda X: clf.predict(feat.extract(X, spec))
                else:
                    m, _ = train_dl(name, Xtr, ytr, spec=spec, seed=k, **HP[name])
                    pred = m.predict
                ev = {p: metrics(D["y"][te], pred(D[p][te])) for p in PLACES}
                with out.open("a") as f:
                    f.write(json.dumps({"model": name, "input": spec, "train_on": place, "fold": k,
                                        "test_subjects": test_subj.tolist(), "eval": ev}) + "\n")
                print(f"{name:5s} {spec:4s} train={place:5s} fold{k}  " +
                      "  ".join(f"{p} {ev[p]['acc']:.3f}" for p in PLACES), flush=True)
