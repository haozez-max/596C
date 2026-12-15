"""Train the four-channel CNN and export its CPU inference checkpoint."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from har.data import ROOT, load
from har.train import train_dl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dataset-cache", type=Path, help="Optional prebuilt UCI HAR cache")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.dataset_cache:
        with np.load(args.dataset_cache, allow_pickle=False) as data:
            windows, labels = data["Xtr"], data["ytr"]
    else:
        data = load()
        windows, labels = data["Xtr"], data["ytr"]

    trained, _ = train_dl(
        "CNN", windows, labels, spec="INV", seed=0, epochs=40,
        bs=64, lr=1e-3, wd=1e-2, device=args.device, log_every=5,
    )
    target = ROOT / "checkpoints" / "cnn_inv.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {name: value.cpu() for name, value in trained.model.state_dict().items()},
        "mean": trained.mu.cpu(),
        "std": trained.sd.cpu(),
    }, target)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
