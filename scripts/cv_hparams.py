"""Pick epochs / weight decay per model with 3-fold subject-grouped CV on the 21 TRAINING subjects only."""
import itertools, json, sys
import numpy as np, torch
sys.path.insert(0, ".")
from har.data import load
from har.train import metrics, train_dl
torch.backends.cudnn.benchmark = True
D = load()
subj = np.unique(D["str"]); rng = np.random.default_rng(0); rng.shuffle(subj)
folds = np.array_split(subj, 3)
grid = list(itertools.product([20, 40], [1e-4, 1e-2]))
res = {}
for name in ["MLP", "CNN", "LSTM", "GRU"]:
    res[name] = {}
    for ep, wd in grid:
        f1s = []
        for k, vs in enumerate(folds):
            va = np.isin(D["str"], vs)
            m, _ = train_dl(name, D["Xtr"][~va], D["ytr"][~va], epochs=ep, wd=wd, seed=k)
            f1s.append(metrics(D["ytr"][va], m.predict(D["Xtr"][va]))["f1"])
        res[name][f"ep{ep}_wd{wd}"] = {"mean": float(np.mean(f1s)), "folds": f1s}
        print(f"{name:5s} ep {ep:3d} wd {wd:g}: cv macro-F1 {np.mean(f1s):.4f}  {np.round(f1s, 4)}", flush=True)
json.dump(res, open("results/cv_hparams.json", "w"), indent=1)
