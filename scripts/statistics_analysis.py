"""Rebuild the UCI HAR report (incl. paired subject bootstrap) from saved predictions. No raw data needed."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from har.data import CLASSES
from har.experiments import Job, ROOT, ANGLES, jobs


def paired(a, b, subjects, seed=2026):
    """Paired participant bootstrap. Estimand is the mean participant difference."""
    diff = np.array([(a[subjects == s] - b[subjects == s]).mean() for s in np.unique(subjects)])
    samples = np.random.default_rng(seed).choice(diff, (10000, len(diff))).mean(axis=1)
    return np.r_[diff.mean(), np.quantile(samples, [0.025, 0.975])] * 100


def aggregate(root, split="test", stage=None):
    folder = root / split
    if stage:
        required = set(jobs(stage, split=split))
        missing = [j.key for j in required if not (folder / (j.key + ".json")).exists()]
        if missing:
            raise ValueError(f"{len(missing)} missing jobs, e.g. {sorted(missing)[:3]}")
    records = defaultdict(list)
    subjects = truth = indices = None
    costs = []
    seen = set()
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        proto = row["protocol"]
        j = Job(**proto["job"])
        if j.split != split or j.key != path.stem or j in seen:
            raise ValueError(f"Invalid identity in {path}")
        seen.add(j)
        expected = {"0"} | {f"{angle}_r{i}" for i in range(proto["repeats"]) for angle in ANGLES[1:]}
        if stage and j in required:
            count = (1 if split == "validation" else 5) if (j.length == 128 or j.spec == "INV") and j.spec != "561" else 0
            if proto["repeats"] != count or (
                not j.svm and proto["epochs"] != (10 if split == "validation" else 40)
            ):
                raise ValueError(f"Unexpected training or rotation protocol in {path}")
        label = f"{j.model} {j.spec} {j.aug} {j.length}"
        if j.model == "SVM561":
            label = "SVM561"
        with np.load(path.with_suffix(".npz")) as z:
            y, s, idx = z["y"], z["subject"], z["index"]
            if (
                set(row["eval"]) != expected
                or len(np.unique(idx)) != len(y)
                or len(y) != len(s)
                or len(y) != len(idx)
                or not np.isin(y, np.arange(6)).all()
            ):
                raise ValueError(f"Missing tests or duplicate windows in {path}")
            for key, ev in row["eval"].items():
                pred = z["p_" + key]
                if not np.isin(pred, np.arange(6)).all() or pred.shape != y.shape:
                    raise ValueError(f"Invalid predictions in {path}")
                cm = np.bincount(y.astype(int) * 6 + pred, minlength=36).reshape(6, 6)
                f1 = np.mean(2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)))
                diagonal = cm.diagonal()
                if (
                    not np.array_equal(cm, ev["cm"])
                    or not np.isclose((pred == y).mean(), ev["acc"])
                    or not np.isclose(f1, ev["f1"])
                    or not np.isclose(diagonal[:3].sum() / cm[:3].sum(), ev["acc_dynamic"])
                    or not np.isclose(diagonal[3:].sum() / cm[3:].sum(), ev["acc_static"])
                ):
                    raise ValueError(f"Predictions and metrics disagree in {path} at {key}")
            if subjects is None:
                subjects, truth, indices = s, y, idx
            if not all(np.array_equal(x, t) for x, t in zip((s, y, idx), (subjects, truth, indices))):
                raise ValueError(f"Window mismatch in {path}")
            records[label].append((j, row["eval"], z["p_0"]))
        if "cost" in row:
            costs.append((label, row["cost"]))
    if not records:
        raise ValueError(f"No saved runs in {folder}")
    return records, subjects, truth, costs


def fmt(x):
    return f"{100*x:.2f}"


def table(headers, rows):
    return (
        ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        + [""]
    )


def draw_curves(series, folder, filename, xlabel):
    if not series:
        return
    fig, ax = plt.subplots(figsize=(9, 5.3))
    for name, curve in series.items():
        if len(curve) > 1:
            x = sorted(curve)
            ax.plot(x, [curve[k] * 100 for k in x], marker="o", label=name)
    if not ax.lines:
        plt.close(fig)
        return
    ax.set(xlabel=xlabel, ylabel="Accuracy (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(folder / (filename + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def report(root, split="test", stage=None):
    records, sub, y, costs = aggregate(root, split, stage)
    out = root / ("report_" + split)
    out.mkdir(exist_ok=True, parents=True)
    main, cls, people, angles, conf, paired_rows = [], [], [], [], [], []
    windows = defaultdict(dict)
    curves = {}
    correct = {}
    for name, rows in sorted(records.items()):
        j = rows[0][0]
        acc = np.array([r["0"]["acc"] for _, r, _ in rows])
        f1 = np.mean([r["0"]["f1"] for _, r, _ in rows])
        correct[name] = np.mean([p == y for _, _, p in rows], axis=0)
        main.append(
            [
                name,
                len(acc),
                fmt(acc.mean()),
                fmt(acc.std(ddof=1)) if len(acc) > 1 else "–",
                fmt(f1),
                *[fmt(np.mean([e["0"][k] for _, e, _ in rows])) for k in ("acc_static", "acc_dynamic")],
            ]
        )
        for s in np.unique(sub):
            people.append([name, int(s), int((sub == s).sum()), fmt(correct[name][sub == s].mean())])
        scores = np.mean(
            [
                precision_recall_fscore_support(y, p, labels=range(6), zero_division=0)[:3]
                for _, _, p in rows
            ],
            axis=0,
        )
        cls.extend([[name, c, *map(fmt, scores[:, i])] for i, c in enumerate(CLASSES)])
        cm = np.sum([r["0"]["cm"] for _, r, _ in rows], 0)
        conf.extend([[name, c, *map(fmt, cm[i] / cm[i].sum())] for i, c in enumerate(CLASSES)])
        if j.aug == "none" and j.spec in ("BGT", "INV"):
            windows[j.model + " " + j.spec][j.length / 50] = acc.mean()
        if len(rows[0][1]) > 1:
            curve = {
                a: np.mean(
                    [v["acc"] for _, e, _ in rows for k, v in e.items() if int(k.split("_")[0]) == a]
                )
                for a in ANGLES
            }
            curves[name] = curve
            angles.append(
                [
                    name,
                    *map(fmt, curve.values()),
                    fmt(min(curve.values())),
                    fmt(np.mean(list(curve.values()))),
                ]
            )
    for name, a in correct.items():
        for base in (
            "SVM561",
            "CNN BGT none 128",
            "CNN INV none 128",
            "SVM BGT none 128",
            "SVM INV none 128",
        ):
            if base in correct and base != name:
                result = paired(a, correct[base], sub)
                paired_rows.append([name, base, *[f"{v:+.2f}" for v in result]])
    lines = [
        f"# UCI HAR results from saved window predictions ({split})",
        "",
        "Each configuration lists the model, input, augmentation, and window length. A full window has 128 samples (2.56 s). "
        "Accuracy and macro-F1 are percentages. N counts seeds; deterministic SVM runs use N = 1.",
        "",
    ]
    lines += table(["Configuration", "N", "Accuracy", "Seed SD", "Macro-F1", "Static", "Dynamic"], main)
    if angles:
        lines += ["## Simulated rotation", "", "Results average seeds and rotation axes at each angle, then weight all nine angles equally.", ""]
        lines += table(["Configuration", *[str(a) + "°" for a in ANGLES], "Minimum", "Mean"], angles)
    if paired_rows:
        lines += [
            "## Paired differences",
            "",
            "Average correctness across seeds, then weight participants equally. The exploratory 95% intervals use 10,000 paired participant bootstrap samples. Differences are in percentage points.",
            "",
        ]
        lines += table(["Model A", "Model B", "A minus B", "95% lower bound", "95% upper bound"], paired_rows)
    if costs:
        lines += [
            "## Single-thread CPU latency",
            "",
            "Values are median and 95th percentile in milliseconds. Total timing starts with a preprocessed sensor window. SVM classification includes scaling. "
            "The feature extraction time for the official 561 features was unavailable. Timings depend on hardware and implementation. "
            "See results/cost.json for the operation counts and benchmark details.",
            "",
        ]

        def latency(c, k):
            return f"{c[k]['median_ms']:.3f} / {c[k]['p95_ms']:.3f}" if k in c else "–"

        lines += table(
            ["Configuration", "Platform", "Preprocessing", "Classification", "Total"],
            [
                [
                    name,
                    c["machine"],
                    latency(c, "preprocess"),
                    latency(c, "classify" if "classify" in c else "classifier_only"),
                    latency(c, "total"),
                ]
                for name, c in costs
            ],
        )
    if (root / "cv_confirm.json").exists() and split == "test":
        cv = json.loads((root / "cv_confirm.json").read_text())
        lines += [
            "## Cross-validation on training participants",
            "",
            "CNN scores average two seeds within each fold. SVM regularization is selected within each training fold. Standard deviations are across three folds.",
            "",
        ]
        lines += table(
            ["Model", "Accuracy", "Fold SD", "Macro-F1", "Fold SD"],
            [
                [k, *[fmt(r[m][v]) for m in ("acc", "f1") for v in ("mean", "fold_sd")]]
                for k, r in cv.items()
            ],
        )
    if records:
        lines += ["## Static and dynamic classes", ""] + table(["Model", "Class", "Precision", "Recall", "F1"], cls)
        lines += ["## Accuracy by participant", ""] + table(["Model", "Participant", "Windows", "Accuracy"], people)
        lines += ["## Confusion matrices (row percentages)", ""] + table(["Model", "True class", *CLASSES], conf)
    draw_curves(windows, out, "windows", "Window duration (s)")
    draw_curves(curves, out, "rotations", "Rotation (degrees)")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(out / "summary.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--require", choices=["baseline", "window", "all"])
    a = p.parse_args()
    report(a.out, "validation" if a.validate else "test", a.require)
