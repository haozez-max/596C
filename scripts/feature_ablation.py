"""Hand-crafted feature-group ablation for the simple-features SVM (UCI HAR, 9 unseen test subjects).

For each input (BGT = all 9 raw channels, INV = 4 orientation-invariant channels) the 225 / 72 features
are split into groups. Each group is removed ("drop") or used alone ("only"); the SVM is refit with the
same protocol as the main runs (RBF, C in {1, 10, 100} chosen on 4 held-out training subjects, then refit
on all 21 training subjects). Differences to the full feature set use the paired subject bootstrap.

Writes results/feature_ablation/{results.json, predictions.npz, summary.md}.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from har.data import ROOT, load, val_split
from har.features import extract
from har.train import _fit_svm, metrics
from har.transforms import rotate_np
from scripts.statistics_analysis import paired

# Per-channel features in har.features._per_channel, in order (18 per channel).
PER_CHANNEL = ["mean", "std", "min", "max", "median", "p25", "p75", "mad", "energy", "skew", "kurtosis",
               "dom_freq", "band_0.3-1", "band_1-3", "band_3-6", "band_6-12", "band_12-25", "spec_entropy"]
STAT_GROUPS = {
    "level": ["mean", "min", "max", "median", "p25", "p75"],  # signal level, includes gravity offset
    "spread": ["std", "mad", "energy"],
    "shape": ["skew", "kurtosis"],
    "frequency": ["dom_freq", "band_0.3-1", "band_1-3", "band_3-6", "band_6-12", "band_12-25", "spec_entropy"],
}
INV_CHANNELS = ["a_vertical", "a_horizontal", "w_vertical", "w_horizontal"]
ANGLE, REPEATS = 90, 5


def columns(spec):
    """Describe every feature column: (sensor, channel, feature)."""
    cols = []
    if spec == "INV":
        for f in PER_CHANNEL:
            cols += [("INV", ch, f) for ch in INV_CHANNELS]
        return cols
    for sensor in spec:
        for f in PER_CHANNEL:
            cols += [(sensor, ch, f) for ch in ("x", "y", "z", "magnitude")]
        cols += [(sensor, pair, "axis_corr") for pair in ("xy", "xz", "yz")]
    return cols


def groups(spec):
    cols = columns(spec)
    out = {name: [c[2] in feats for c in cols] for name, feats in STAT_GROUPS.items()}
    if spec == "INV":
        out["vertical"] = [c[1].endswith("vertical") and not c[1].endswith("horizontal") for c in cols]
        out["horizontal"] = [c[1].endswith("horizontal") for c in cols]
        out["accel"] = [c[1].startswith("a_") for c in cols]
        out["gyro"] = [c[1].startswith("w_") for c in cols]
    else:
        out["axis_corr"] = [c[2] == "axis_corr" for c in cols]
        out["xyz_axes"] = [c[1] in ("x", "y", "z") for c in cols]
        out["magnitude"] = [c[1] == "magnitude" for c in cols]
        for sensor, name in zip("BGT", ("body_acc", "gyro", "total_acc")):
            out[name] = [c[0] == sensor for c in cols]
    return {k: np.array(v) for k, v in out.items()}


def configs(spec):
    """full, then drop / only per group; a feature set already listed (e.g. drop vertical == only
    horizontal for INV) is skipped."""
    seen = []
    items = [("full", np.ones(len(columns(spec)), bool))]
    for name, mask in groups(spec).items():
        items += [(f"drop {name}", ~mask), (f"only {name}", mask)]
    for name, mask in items:
        if not any(np.array_equal(mask, m) for m in seen):
            seen.append(mask)
            yield name, mask


def fit_eval(spec, name, mask, F, d, tr, va, rotated):
    Ftr, Fte = F["tr"][:, mask], F["te"][:, mask]
    model, info = _fit_svm(Ftr[tr], d["ytr"][tr], Ftr[va], d["ytr"][va], Ftr, d["ytr"], [1, 10, 100])
    pred = model.predict(Fte)
    row = dict(spec=spec, config=name, n_features=int(mask.sum()), C=info["C"], **metrics(d["yte"], pred))
    if rotated:
        accs = [(model.predict(Fr[:, mask]) == d["yte"]).mean() for Fr in rotated]
        row[f"acc_rot{ANGLE}"] = float(np.mean(accs))
    return row, pred


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "feature_ablation")
    p.add_argument("--jobs", type=int, default=-1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = load()
    tr, va = val_split(d["str"])
    rows, preds = [], {}
    for spec in ("BGT", "INV"):
        assert len(columns(spec)) == extract(d["Xte"][:2], spec).shape[1]
        F = {"tr": extract(d["Xtr"], spec), "te": extract(d["Xte"], spec)}
        rotated = [] if spec == "INV" else [
            extract(rotate_np(d["Xte"], ANGLE, 2026 + i), spec) for i in range(REPEATS)
        ]
        todo = list(configs(spec))
        done = Parallel(n_jobs=a.jobs, verbose=5)(
            delayed(fit_eval)(spec, name, mask, F, d, tr, va, rotated) for name, mask in todo
        )
        for (row, pred), (name, _) in zip(done, todo):
            rows.append(row)
            preds[f"{spec}|{name}"] = pred.astype(np.int8)
            print(spec, name, row["n_features"], round(row["acc"], 4), flush=True)
    full = {s: preds[f"{s}|full"] == d["yte"] for s in ("BGT", "INV")}
    for row in rows:
        diff = paired((preds[f"{row['spec']}|{row['config']}"] == d["yte"]).astype(float),
                      full[row["spec"]].astype(float), d["ste"])
        row["diff_vs_full"] = diff.tolist()
    np.savez_compressed(a.out / "predictions.npz", y=d["yte"], subject=d["ste"],
                        **{k.replace("|", "__").replace(" ", "_"): v for k, v in preds.items()})
    (a.out / "results.json").write_text(json.dumps(rows, indent=1))
    write_summary(rows, a.out)


def write_summary(rows, out):
    lines = ["# Feature group ablation (RBF SVM, nine UCI HAR test participants)", "",
             "Drop removes one group and only keeps one group. Differences from the full set are in percentage points. "
             "The 95% intervals use 10,000 paired participant bootstrap samples. C is tuned on training participants. "
             f"The {ANGLE}° test averages {REPEATS} random rotation repeats. INV is rotation invariant.", ""]
    for spec, title in (("BGT", "Nine raw channels (225 features)"), ("INV", "Four gravity-based channels (72 features)")):
        keep = {name for name, _ in configs(spec)}
        sub = [r for r in rows if r["spec"] == spec and r["config"] in keep]
        rot = spec == "BGT"
        lines += [f"## {title}", "",
                  "| Configuration | Features | C | Accuracy | Macro-F1 | Static | Dynamic | Change from full | 95% interval |"
                  + (f" {ANGLE}° rotation |" if rot else ""),
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|" + ("---:|" if rot else "")]
        for r in sub:
            dlt, lo, hi = r["diff_vs_full"]
            cells = [r["config"], r["n_features"], r["C"], f"{100*r['acc']:.2f}", f"{100*r['f1']:.2f}",
                     f"{100*r['acc_static']:.2f}", f"{100*r['acc_dynamic']:.2f}",
                     "–" if r["config"] == "full" else f"{dlt:+.2f}",
                     "–" if r["config"] == "full" else f"[{lo:+.2f}, {hi:+.2f}]"]
            if rot:
                cells.append(f"{100*r[f'acc_rot{ANGLE}']:.2f}")
            lines.append("| " + " | ".join(map(str, cells)) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(out / "summary.md")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary-only"]:
        folder = ROOT / "results" / "feature_ablation"
        write_summary(json.loads((folder / "results.json").read_text()), folder)
    else:
        main()
