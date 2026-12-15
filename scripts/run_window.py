"""UCI HAR runs with saved predictions: window-length study and 128-step controls."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from har import data
from har.experiments import ROOT, jobs, run_job, uci_split


def main(default="window"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["window", "baseline", "all"],
        default=default,
    )
    parser.add_argument("--part", choices=["dl", "svm", "both"], default="both")
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument(
        "--validate", action="store_true", help="Training subjects only, one seed, 10 epochs"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    split = "validation" if args.validate else "test"
    uci = None
    for job in jobs(args.stage, split=split):
        if args.part != "both" and job.svm != (args.part == "svm"):
            continue
        if args.dry_run:
            print(job.key)
            continue
        if uci is None:
            uci = uci_split(data.load(), split)
        run_job(
            job,
            uci,
            args.out,
            device=args.device,
            epochs=10 if args.validate else 40,
            repeats=1 if args.validate else 5,
            timing=0 if args.validate else 300,
        )


if __name__ == "__main__":
    main()
