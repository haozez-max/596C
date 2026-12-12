"""Same 3-fold subject CV (training subjects only) for the SVM baselines, for a like-for-like comparison."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from har.data import load
from har.train import metrics, _svm
from har import features as feat
D = load()
subj = np.unique(D["str"]); rng = np.random.default_rng(0); rng.shuffle(subj)
folds = np.array_split(subj, 3)
FS = {"BGT": feat.extract(D["Xtr"], "BGT"), "INV": feat.extract(D["Xtr"], "INV")}
res = {}
for name, F, kernel, C in [("SVM561_linear", D["Ftr"], "linear", 0.1), ("SVMsimple_BGT", FS["BGT"], "rbf", 100),
                           ("SVMsimple_INV", FS["INV"], "rbf", 10)]:
    accs, f1s = [], []
    for vs in folds:
        va = np.isin(D["str"], vs)
        r = metrics(D["ytr"][va], _svm(kernel, C).fit(F[~va], D["ytr"][~va]).predict(F[va]))
        accs.append(r["acc"]); f1s.append(r["f1"])
    res[name] = {"acc": float(np.mean(accs)), "acc_sd": float(np.std(accs, ddof=1)), "f1": float(np.mean(f1s)),
                 "f1_sd": float(np.std(f1s, ddof=1))}
    print(f"{name}: CV acc {100*np.mean(accs):.1f} ± {100*np.std(accs, ddof=1):.1f}  f1 {100*np.mean(f1s):.1f} ± {100*np.std(f1s, ddof=1):.1f}")
json.dump(res, open("results/cv_confirm_svm.json", "w"), indent=1)
