"""Small hand-crafted feature set for the "simple features + SVM" baseline.

Unlike the official 561 UCI features, these are computed from the raw windows, so they can be
recomputed for any channel subset or after rotating the sensor.
"""
import numpy as np
import torch
from scipy import stats

from .transforms import INVARIANT, TRIAD, derive

FS = 50.0
BANDS = [(0.3, 1), (1, 3), (3, 6), (6, 12), (12, 25)]


def _per_channel(x):
    """x: [N, L, C] -> [N, C * F]"""
    N, L, C = x.shape
    mean = x.mean(1)
    centred = x - mean[:, None]
    feats = [
        mean, x.std(1), x.min(1), x.max(1), np.median(x, 1),
        np.percentile(x, 25, axis=1), np.percentile(x, 75, axis=1),
        np.abs(centred).mean(1), (x ** 2).mean(1),
        np.nan_to_num(stats.skew(x, axis=1)), np.nan_to_num(stats.kurtosis(x, axis=1)),
    ]
    spec = np.abs(np.fft.rfft(centred, axis=1)) ** 2  # [N, L//2+1, C]
    freqs = np.fft.rfftfreq(L, 1 / FS)
    total = spec[:, 1:].sum(1) + 1e-12
    feats.append(freqs[1:][spec[:, 1:].argmax(1)])  # dominant frequency
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        feats.append(spec[:, m].sum(1) / total)  # relative band power
    p = spec[:, 1:] / total[:, None]
    feats.append(-(p * np.log(p + 1e-12)).sum(1))  # spectral entropy
    return np.concatenate(feats, axis=1)


def extract(x, spec):
    """x: [N, L, 9] raw windows (numpy) -> feature matrix for the given input spec."""
    xt = torch.from_numpy(np.ascontiguousarray(x))
    if spec in INVARIANT:
        return _per_channel(derive(xt, spec).numpy()).astype(np.float32)
    blocks = []
    for c in spec:
        tri = x[..., TRIAD[c]]
        mag = np.linalg.norm(tri, axis=-1, keepdims=True)
        blocks.append(_per_channel(np.concatenate([tri, mag], axis=-1)))
        corr = []
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            a = tri[..., i] - tri[..., i].mean(1, keepdims=True)
            b = tri[..., j] - tri[..., j].mean(1, keepdims=True)
            corr.append((a * b).sum(1) / (np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)) + 1e-12))
        blocks.append(np.stack(corr, axis=1))
    return np.concatenate(blocks, axis=1).astype(np.float32)
