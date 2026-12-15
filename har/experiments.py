"""Resumable UCI HAR runs that save per-window predictions (for paired statistics).

Each run writes results/uci/test/<key>.json (metrics) and <key>.npz (predictions).
Legacy result files (results/*.jsonl) are never touched.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import os

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import data, features
from .benchmark import benchmark
from .train import metrics, train_dl, svm_simple, _fit_svm
from .transforms import center_crop, rotate_np

ROOT = data.ROOT / "results" / "uci"
ANGLES = (0, 15, 30, 45, 60, 90, 120, 150, 180)
LENGTHS = (32, 64, 96, 128)
BASE = [("CNN", "BGT", "none"), ("CNN", "INV", "none"), ("SVM", "BGT", "none")]
CONTROL = [("SVM561", "561", "none"), ("SVM", "INV", "none")] + [
    (m, "BGT", a) for m in ("CNN", "SVM") for a in ("rot30", "rotfull")
]


@dataclass(frozen=True)
class Job:
    model: str
    spec: str
    aug: str
    length: int = 128
    seed: int = 0
    # place / fold are kept only so keys and protocols match the saved runs.
    place: str = ""
    fold: int = -1
    split: str = "test"

    @property
    def key(self):
        return (
            f"{self.model}-{self.spec}-{self.aug}-{self.length}-s{self.seed}-{self.place}-f{self.fold}"
        )

    @property
    def svm(self):
        return self.model.startswith("SVM")


def jobs(stage, seeds=5, split="test"):
    """stage: window (input duration study), baseline (all 128-step controls) or all."""
    items = []
    if stage in ("window", "all"):
        items += [(cfg, length) for length in LENGTHS for cfg in BASE]
    if stage in ("baseline", "all"):
        items += [(cfg, 128) for cfg in BASE + CONTROL]
    for cfg, length in dict.fromkeys(items):
        for seed in range(1 if split == "validation" or cfg[0].startswith("SVM") else seeds):
            yield Job(*cfg, length, seed, split=split)


def uci_split(d, split):
    if split == "test":
        if np.intersect1d(d["str"], d["ste"]).size:
            raise ValueError("Train/test subject overlap")
        return d
    tr, va = data.val_split(d["str"], seed=42)
    return {
        k + suffix: d[k + "tr"][mask]
        for k in ("X", "s", "F", "y")
        for suffix, mask in (("tr", tr), ("te", va))
    }


def test_inputs(x, repeats):
    yield "0", x
    for i in range(repeats):
        for angle in ANGLES[1:]:
            yield f"{angle}_r{i}", rotate_np(x, angle, 2026 + i)


def run_job(job, d, out, *, device="cuda", epochs=40, repeats=5, timing=300):
    """One config per atomic file. A partial write never marks a run complete."""
    out = Path(out) / job.split
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        version=2,
        job=asdict(job),
        epochs=None if job.svm else epochs,
        repeats=repeats if job.spec != "561" and (job.length == 128 or job.spec == "INV") else 0,
        timing=timing if job.seed == 0 else 0,
    )
    path = out / (job.key + ".json")
    pred_path = path.with_suffix(".npz")
    if path.exists() and pred_path.exists():
        old = json.loads(path.read_text())
        if old["protocol"] == protocol:
            print("skip", job.key, flush=True)
            return
        raise ValueError(f"Different protocol for {path}. Choose another --out.")
    print("run", job.key, flush=True)
    x, y = center_crop(d["Xtr"], job.length), d["ytr"]
    xt = d["Fte"] if job.spec == "561" else center_crop(d["Xte"], job.length)
    truth, subjects = d["yte"], d["ste"]
    indices = np.arange(len(truth))
    tests = test_inputs(xt, protocol["repeats"])
    tr, va = data.val_split(d["str"])
    if job.model == "SVM561":
        F = d["Ftr"]
        model, info = _fit_svm(F[tr], y[tr], F[va], y[va], F, y, [0.01, 0.1, 1.0], "linear")
        predict = model.predict
    elif job.svm:
        model, info = svm_simple(dict(Xtr=x, ytr=y), tr, va, job.spec, job.aug)

        def predict(a):
            return model.predict(features.extract(a, job.spec))

    else:
        model, info = train_dl(
            job.model,
            x,
            y,
            spec=job.spec,
            aug=job.aug,
            seed=job.seed,
            epochs=epochs,
            wd=0.01,
            device=device,
            log_every=10,
        )
        predict = model.predict
    record = dict(protocol=protocol, info=info, eval={})
    arrays = dict(y=truth, subject=subjects, index=indices)
    for key, windows in tests:
        p = predict(windows)
        arrays["p_" + key] = p.astype(np.int8)
        record["eval"][key] = metrics(truth, p)
    if protocol["timing"]:
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with threadpool_limits(limits=1):
                record["cost"] = benchmark(model, xt, job.spec, timing)
        finally:
            torch.set_num_threads(threads)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(pred_path)
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(path)
    print(
        job.key,
        {k: round(v["acc"], 4) for k, v in record["eval"].items() if k in ("0", "90_r0")},
        flush=True,
    )
