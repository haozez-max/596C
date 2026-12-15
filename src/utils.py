"""Load a batch of preprocessed UCI HAR windows."""

import numpy as np


def load_windows(path):
    with np.load(path, allow_pickle=False) as data:
        windows = data["windows"].astype(np.float32)
        labels = data["labels"] if "labels" in data else None
    if windows.ndim != 3 or windows.shape[1:] != (128, 9) or len(windows) == 0:
        raise ValueError("Expected a nonempty windows array with shape (N, 128, 9).")
    if not np.isfinite(windows).all():
        raise ValueError("Windows must contain only finite values.")
    if labels is not None and (
        labels.shape != (len(windows),) or labels.dtype.kind not in "iu"
        or np.any((labels < 0) | (labels >= 6))
    ):
        raise ValueError("Labels must be integer class IDs from 0 to 5, one per window.")
    return windows, labels
