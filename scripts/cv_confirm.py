"""Confirm the CNN findings with 3-fold subject CV on TRAINING subjects only (no test data)."""
import json, sys
import numpy as np, torch
sys.path.insert(0, ".")
from har.data import load
from har.train import metrics, train_dl
torch.backends.cudnn.benchmark = True
D = load()
subj = np.unique(D["str"]); rng = np.random.default_rng(0); rng.shuffle(subj)
folds = np.array_split(subj, 3)
res = {}
for spec, aug in [("BGT", "none"), ("BGT", "rot30"), ("INV", "none")]:
    f1s, accs = [], []
    for k, vs in enumerate(folds):
        va = np.isin(D["str"], vs)
        for seed in range(2):
            m, _ = train_dl("CNN", D["Xtr"][~va], D["ytr"][~va], spec=spec, aug=aug, seed=seed, epochs=40, wd=1e-2)
            r = metrics(D["ytr"][va], m.predict(D["Xtr"][va])); f1s.append(r["f1"]); accs.append(r["acc"])
    res[f"{spec}_{aug}"] = {"acc": float(np.mean(accs)), "acc_sd": float(np.std(accs, ddof=1)),
                            "f1": float(np.mean(f1s)), "f1_sd": float(np.std(f1s, ddof=1))}
    print(f"CNN {spec} {aug}: CV acc {100*np.mean(accs):.1f} ± {100*np.std(accs, ddof=1):.1f}  "
          f"f1 {100*np.mean(f1s):.1f} ± {100*np.std(f1s, ddof=1):.1f}", flush=True)
json.dump(res, open("results/cv_confirm.json", "w"), indent=1)
