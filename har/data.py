"""UCI HAR loading.

Raw window tensor layout: [N, 128, 9] with channels
    0:3  body_acc  x,y,z   (g, gravity removed)
    3:6  body_gyro x,y,z   (rad/s)
    6:9  total_acc x,y,z   (g, includes gravity)
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "uci_har" / "UCI HAR Dataset"
CACHE = ROOT / "data" / "processed" / "uci_har.npz"

CLASSES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
DYNAMIC = [0, 1, 2]
STATIC = [3, 4, 5]
SIGNALS = ["body_acc", "body_gyro", "total_acc"]


def _load_split(split):
    d = RAW_DIR / split
    chans = []
    for sig in SIGNALS:
        for ax in "xyz":
            chans.append(np.loadtxt(d / "Inertial Signals" / f"{sig}_{ax}_{split}.txt", dtype=np.float32))
    X = np.stack(chans, axis=-1)  # [N, 128, 9]
    y = np.loadtxt(d / f"y_{split}.txt", dtype=np.int64) - 1
    s = np.loadtxt(d / f"subject_{split}.txt", dtype=np.int64)
    F = np.loadtxt(d / f"X_{split}.txt", dtype=np.float32)  # official 561 features
    return X, y, s, F


def load():
    if not CACHE.exists():
        Xtr, ytr, str_, Ftr = _load_split("train")
        Xte, yte, ste, Fte = _load_split("test")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, Xtr=Xtr, ytr=ytr, str=str_, Ftr=Ftr, Xte=Xte, yte=yte, ste=ste, Fte=Fte)
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


def val_split(subjects, n_val=4, seed=0):
    """Hold out n_val training subjects (used only for hyper-parameter checks)."""
    uniq = np.unique(subjects)
    rng = np.random.default_rng(seed)
    val_subj = rng.choice(uniq, size=n_val, replace=False)
    is_val = np.isin(subjects, val_subj)
    return ~is_val, is_val
