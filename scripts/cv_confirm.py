"""3-fold subject CV. Average seeds inside each fold before measuring fold spread."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from har.data import load, val_split
from har.features import extract
from har.experiments import ROOT, BASE, CONTROL
from har.train import metrics, train_dl, _fit_svm


def summarize(values):
    values = np.asarray(values, dtype=float)
    means = values.mean(axis=1)
    return {
        "mean": float(means.mean()),
        "fold_sd": float(means.std(ddof=1)),
        "fold_means": means.tolist(),
        "seed_sd_per_fold": values.std(axis=1, ddof=1).tolist() if values.shape[1] > 1 else None,
        "values": values.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--part", choices=("svm", "dl", "both"), default="both")
    parser.add_argument("--all", action="store_true", help="Include SVM and rotation controls")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "cv_confirm.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    d = load()
    subj = np.unique(d["str"])
    np.random.default_rng(0).shuffle(subj)
    folds = np.array_split(subj, 3)
    configs = (
        BASE + CONTROL if args.all else [BASE[0], BASE[1], ("CNN", "BGT", "rot30")]
    )
    for name, spec, aug in configs:
        key = f"{name}_{spec}_{aug}"
        svm = name.startswith("SVM")
        if key in res or (args.part != "both" and svm != (args.part == "svm")):
            continue
        if svm and aug != "none":
            continue
        if svm:
            features = d["Ftr"] if spec == "561" else extract(d["Xtr"], spec)
        scores = []
        c_values = []
        for vs in folds:
            va = np.isin(d["str"], vs)
            if svm:
                # Choose C inside the outer training fold only.
                train, dev = val_split(d["str"][~va])
                x, y = features[~va], d["ytr"][~va]
                grid, kernel = ([0.01, 0.1, 1.0], "linear") if spec == "561" else ([1, 10, 100], "rbf")
                m, info = _fit_svm(x[train], y[train], x[dev], y[dev], x, y, grid, kernel)
                scores.append([metrics(d["ytr"][va], m.predict(features[va]))])
                c_values.append(info["C"])
                continue
            runs = []
            for seed in range(2):
                model, _ = train_dl(
                    name,
                    d["Xtr"][~va],
                    d["ytr"][~va],
                    spec=spec,
                    aug=aug,
                    seed=seed,
                    epochs=40,
                    wd=0.01,
                    device=args.device,
                )
                runs.append(metrics(d["ytr"][va], model.predict(d["Xtr"][va])))
            scores.append(runs)
        res[key] = {
            metric: summarize([[r[metric] for r in fold] for fold in scores]) for metric in ("acc", "f1")
        }
        res[key]["subjects"] = [s.tolist() for s in folds]
        if svm:
            res[key]["C_by_fold"] = c_values
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2))
        tmp.replace(path)
        print(key, res[key]["acc"], flush=True)


if __name__ == "__main__":
    main()
