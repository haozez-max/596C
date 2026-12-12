"""PAMAP2 -> UCI-HAR-style windows for the same six activities, one array per sensor placement.

PAMAP2 has three IMUs (dominant wrist "hand", "chest", dominant "ankle") sampled at 100 Hz.
We keep the protocol activities that match UCI HAR, and process every placement the way UCI HAR was
processed: 50 Hz, median + 20 Hz low-pass filter, gravity split with a 0.3 Hz Butterworth filter,
2.56 s windows (128 samples) with 50% overlap. Output layout matches har.data: [body_acc, gyro, total_acc].
"""
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "pamap2"
CACHE = ROOT / "data" / "processed" / "pamap2.npz"

# PAMAP2 activity id -> UCI HAR class index (Walking, Upstairs, Downstairs, Sitting, Standing, Lying)
ACT_MAP = {4: 0, 12: 1, 13: 2, 2: 3, 3: 4, 1: 5}
PLACEMENTS = {"hand": 3, "chest": 20, "ankle": 37}  # 0-based first column of each IMU block
G = 9.80665
FS_IN, FS = 100, 50
WIN, HOP = 128, 64


def _find_protocol_dir():
    hits = sorted(RAW_DIR.rglob("Protocol"))
    if not hits:
        raise FileNotFoundError(f"PAMAP2 Protocol folder not found under {RAW_DIR}")
    return hits[0]


def _process_segment(acc, gyro):
    """acc [T,3] in m/s^2, gyro [T,3] rad/s at 100 Hz -> [T/2, 9] at 50 Hz in UCI layout."""
    acc = signal.decimate(acc, 2, axis=0, zero_phase=True) / G
    gyro = signal.decimate(gyro, 2, axis=0, zero_phase=True)
    b20, a20 = signal.butter(3, 20, fs=FS)
    acc = signal.filtfilt(b20, a20, signal.medfilt(acc, (3, 1)), axis=0)
    gyro = signal.filtfilt(b20, a20, signal.medfilt(gyro, (3, 1)), axis=0)
    bg, ag = signal.butter(3, 0.3, fs=FS)
    grav = signal.filtfilt(bg, ag, acc, axis=0)
    return np.concatenate([acc - grav, gyro, acc], axis=1).astype(np.float32)


def _windows(x):
    n = (len(x) - WIN) // HOP + 1
    if n <= 0:
        return np.zeros((0, WIN, x.shape[1]), np.float32)
    return np.stack([x[i * HOP:i * HOP + WIN] for i in range(n)])


def build():
    proto = _find_protocol_dir()
    out = {p: [] for p in PLACEMENTS}
    ys, ss = [], []
    for f in sorted(proto.glob("subject*.dat")):
        sid = int(f.stem.replace("subject", ""))
        d = np.fromfile(f, sep=" ").reshape(-1, 54)  # fast whitespace parser; handles NaN
        act = d[:, 1].astype(int)
        # contiguous runs of one activity
        change = np.flatnonzero(np.diff(act)) + 1
        for seg in np.split(np.arange(len(act)), change):
            a = act[seg[0]]
            if a not in ACT_MAP or len(seg) < 2 * WIN + 50:
                continue
            per_place = {}
            for p, c0 in PLACEMENTS.items():
                acc, gyro = d[seg, c0 + 1:c0 + 4], d[seg, c0 + 7:c0 + 10]  # +-16 g accelerometer, gyroscope
                raw = np.concatenate([acc, gyro], 1)
                ok = ~np.isnan(raw).any(1)
                if ok.mean() < 0.9:
                    per_place = None
                    break
                idx = np.arange(len(raw))
                raw = np.stack([np.interp(idx, idx[ok], raw[ok, k]) for k in range(6)], 1)
                per_place[p] = _windows(_process_segment(raw[:, :3], raw[:, 3:]))
            if per_place is None:
                continue
            n = min(len(w) for w in per_place.values())
            for p in PLACEMENTS:
                out[p].append(per_place[p][:n])
            ys.append(np.full(n, ACT_MAP[a]))
            ss.append(np.full(n, sid))
    arrs = {p: np.concatenate(v) for p, v in out.items()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, y=np.concatenate(ys), s=np.concatenate(ss), **arrs)


def load():
    if not CACHE.exists():
        build()
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}
