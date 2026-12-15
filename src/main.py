"""Classify IMU windows and write the predicted activity for each window."""

import argparse
import csv
from pathlib import Path

from har.data import CLASSES, ROOT
from src.model import load_classifier
from src.utils import load_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/cnn_inv.pt")
    parser.add_argument("--input", type=Path, default=ROOT / "demo/sample_windows.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/demo_predictions.csv")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}. See the README for the download.")
    windows, labels = load_windows(args.input)
    predictions = load_classifier(args.checkpoint).predict(windows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        fields = ["window", "predicted_activity"]
        if labels is not None:
            fields.append("true_activity")
        writer.writerow(fields)
        for index, prediction in enumerate(predictions):
            row = [index, CLASSES[prediction]]
            if labels is not None:
                row.append(CLASSES[labels[index]])
            writer.writerow(row)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
