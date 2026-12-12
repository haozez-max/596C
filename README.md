# IMU-based HAR: final-project experiments

Responds to the proposal feedback: (1) compare against the strong SVM baseline (~96%), (2) input-feature
ablation, (3) evaluation under sensor orientation / placement changes.

## Environment
Python 3.11: `python -m venv .venv && .venv/bin/pip install -r requirements.txt`, then run everything from this
folder with `.venv/bin/python`. (`.venv/` is not in git; on the original machine it reused PyTorch from a conda env.)

## Data
`data/` is not in git (1.7 GB). Download and unzip into these folders:
- `data/raw/uci_har/UCI HAR Dataset/` – UCI HAR (30 subjects, 21 train / 9 test, 50 Hz, 128-step windows),
  from https://archive.ics.uci.edu/dataset/240
- `data/raw/pamap2/PAMAP2_Dataset/Protocol/` – PAMAP2 protocol files (IMUs on wrist, chest, ankle),
  from https://archive.ics.uci.edu/dataset/231
- `data/processed/*.npz` – caches built on first use by `har/data.py` and `har/pamap2.py`.

All results are already in `results/`, so the figures can be redrawn without the raw data, except the
data-slide figures of `scripts/figures_slides.py`, which read one UCI HAR window.

## Code
| File | What it does |
|---|---|
| `har/data.py` | UCI HAR loader, raw windows `[N,128,9]` = body_acc, gyro, total_acc |
| `har/pamap2.py` | PAMAP2 → same 6 classes, same preprocessing as UCI HAR, one array per placement |
| `har/transforms.py` | channel subsets (`B`,`G`,`T`,`BG`,…), orientation-invariant `INV` input, random rotations |
| `har/features.py` | small hand-crafted feature set for the "simple features + SVM" baseline |
| `har/models.py` | MLP, 1D-CNN, LSTM, GRU |
| `har/train.py` | training loop, metrics, SVM baselines |
| `scripts/cv_hparams.py` | picks epochs / weight decay by 3-fold subject CV on the training subjects only |
| `scripts/run_svm561.py` | SVM on the official 561 UCI features (reference) |
| `scripts/run_uci.py --part dl|svm` | UCI HAR: 8 input variants + 2 rotation-augmented variants, eval at 9 test rotations |
| `scripts/run_pamap2.py --part dl|svm` | PAMAP2 train-placement × test-placement, 3 subject folds |
| `scripts/cv_confirm.py`, `scripts/cv_confirm_svm.py` | re-check the key CNN / SVM comparisons by subject CV on training subjects only |
| `scripts/cost.py` | CPU inference latency / size per model |
| `scripts/analyze.py` | writes `results/summary.md` and `figures/*.png` |
| `scripts/figures_slides.py` | slide figures for the final talk (results, plus a real UCI HAR window and class counts for the data slide; colours match the proposal deck) → `figures/slides/` (PNG/PDF/SVG, `source_data.json`, QA audits); run with `PYTHONPATH=<nature-figure skill>/scripts` for the panel-alignment check |

The run scripts are resumable: they append to `results/*.jsonl` and skip finished configs.

## Results
`results/FINDINGS.md` (conclusions, Chinese), `results/summary.md` (all tables), `figures/fig1–fig6`; slide figures in `figures/slides/` (accuracy throughout).

## Protocol
- Test subjects are never used for any choice. Hyper-parameters were chosen once by subject-grouped CV
  on the 21 training subjects (`results/cv_hparams.log`): weight decay 1e-2; 40 epochs for the CNN, 20 for
  the others; AdamW, lr 1e-3 one-cycle, batch 64. Final models train on all 21 training subjects.
- Deep models: 5 seeds per configuration, mean ± SD reported.
- Rotation test: every test window is rotated by a fixed angle θ about a random axis (same rotations for all
  models). This simulates the phone being mounted at a different orientation.
- `INV` input (gravity-based vertical / horizontal decomposition, as suggested in the feedback):
  `g = total_acc − body_acc`, `a_v = body·ĝ`, `a_h = |body − a_v ĝ|`, `w_v = gyro·ĝ`, `w_h = |gyro − w_v ĝ|`.
  Exactly invariant to any rotation of the device.
