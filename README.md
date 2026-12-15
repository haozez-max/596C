# Human Activity Recognition from IMU Signals

This EE 596C project compares support vector machines (SVMs) with a one-dimensional convolutional neural network (CNN) on six activities: walking, walking upstairs, walking downstairs, sitting, standing, and lying. We study how input features, sensor orientation, and sensor placement affect classification on held-out participants.

## Setup

Use Python 3.11 or later. The demo was tested with Python 3.13 and PyTorch 2.9.1. Run the commands below from the repository root. A GPU is optional for the demo.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Pretrained model and demo

[Download the CNN checkpoint](checkpoints/cnn_inv.pt?raw=true). The checkpoint is included with the repository. If you download it separately, save it as `checkpoints/cnn_inv.pt`.

```sh
python demo.py
```

The demo loads the CNN on the CPU, converts six sample windows to four gravity-referenced signals, and writes `results/demo_predictions.csv`. The CSV has one row per window and includes the predicted and reference activities. The six examples illustrate the input and output format. On the full held-out test split, this checkpoint classified 93.62% of 2,947 windows correctly.

You can also use `python -m src.main` with `--input`, `--checkpoint`, and `--output`. Input files are NumPy archives with a `windows` array of shape `[N, 128, 9]` and optional integer `labels` in the order listed above, indexed from zero. Channels are body acceleration XYZ, angular velocity XYZ, and total acceleration XYZ. Windows are sampled at 50 Hz and use the preprocessing of the UCI HAR inertial signals.

## Project layout

| Path | Contents |
| --- | --- |
| `demo.py`, `demo/` | Demo entry point, sample windows, and data attribution |
| `src/main.py` | Inference entry point and CSV export |
| `src/model.py`, `src/utils.py` | Checkpoint loader and input validation |
| `har/` | Model definitions, gravity transform, features, datasets, and training |
| `scripts/` | Checkpoint training, experiments, and report generation |
| `checkpoints/` | CNN weights and training normalization statistics |
| `results/` | Saved metrics, reports, figures, and demo predictions |

## Data and reproducibility

The demo requires only the supplied sample windows. To retrain or rerun the full experiments, extract the datasets to these paths:

- [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) → `data/raw/uci_har/UCI HAR Dataset/`
- [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) → `data/raw/pamap2/PAMAP2_Dataset/Protocol/`

UCI HAR uses the official split of 21 training and nine test participants. Model selection uses the training participants. The CNN uses 40 epochs, batch size 64, AdamW with weight decay 0.01, and a one-cycle learning-rate schedule with a maximum of 0.001. The demo checkpoint is a fresh CPU training run with seed 0. The UCI HAR CNN comparisons report results across five seeds. The rotation evaluation applies one fixed rotation per test window. The PAMAP2 comparison uses three participant-disjoint folds over eight usable participants.

Regenerate the checkpoint on CPU with `python scripts/train_checkpoint.py`. Use `--device cuda` for CUDA training. Rebuild the reports from saved results without downloading the datasets:

```sh
python scripts/statistics_analysis.py --require window
python scripts/feature_ablation.py --summary-only
python -m unittest discover -s tests -v
```

To rerun the main UCI comparison with a fresh output directory, use `python scripts/run_window.py --stage baseline --device cuda --out rerun`, then run `python scripts/statistics_analysis.py --out rerun --require baseline`. For a fresh feature ablation, use `python scripts/feature_ablation.py --out rerun/feature_ablation`. The PAMAP2 experiment uses `python scripts/run_pamap2.py --part dl` or `--part svm`. These scripts resume from existing result records. To repeat PAMAP2 training, move the corresponding JSONL file aside in a working copy before running the command.

## Results

- [Main UCI HAR report](results/uci/report_test/summary.md) includes held-out accuracy, simulated rotation, per-participant comparisons, and confusion matrices.
- [Feature ablation report](results/feature_ablation/summary.md) shows what happens when the RBF SVM is retrained with different groups of features.
- [Original experiment summary](results/summary.md) includes the PAMAP2 placement comparison and model operation counts.

## Acknowledgments

We use UCI Human Activity Recognition Using Smartphones (Anguita et al., ESANN 2013) and PAMAP2 Physical Activity Monitoring (Reiss and Stricker, ISWC 2012). Both datasets are distributed through the UCI Machine Learning Repository. The demo includes six preprocessed test windows from UCI HAR. See [sample attribution](demo/README.md) for details. The experiments use PyTorch, NumPy, SciPy, and scikit-learn.
