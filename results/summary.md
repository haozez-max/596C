## 1. UCI HAR main comparison (all 9 channels, clean test set, 9 unseen subjects)

| Model | Accuracy (%) | Macro-F1 (%) | Params | Train time (s) | Runs |
|---|---|---|---|---|---|
| SVM, official 561 features (linear) | 96.2 | 96.3 | – | 1.7 | 1 |
| SVM, official 561 features (rbf) | 95.5 | 95.4 | – | 0.7 | 1 |
| SVM (simple feats) | 95.1 | 95.2 | 225 features | 0.3 | 1 |
| MLP | 91.8 ± 0.2 | 91.8 ± 0.2 | 328,838 | 1.9 | 5 |
| 1D-CNN | 93.5 ± 0.5 | 93.7 ± 0.4 | 166,086 | 11.3 | 5 |
| LSTM | 91.6 ± 0.7 | 91.8 ± 0.7 | 204,038 | 7.9 | 5 |
| GRU | 90.1 ± 0.4 | 90.2 ± 0.3 | 153,222 | 3.4 | 5 |

## 2. Sitting/Standing confusion (row-normalised, %)

- SVM, 561 official features: Sitting→Standing 12.4%, Standing→Sitting 2.8%, all other off-diagonal mass 1.2% per class
- 1D-CNN, all 9 channels: Sitting→Standing 13.9%, Standing→Sitting 15.2%, all other off-diagonal mass 1.4% per class
- SVM, simple features: Sitting→Standing 10.4%, Standing→Sitting 8.6%, all other off-diagonal mass 1.7% per class

## 3. Input ablation: macro-F1 (%) on clean test set, mean ± SD over seeds

| Input | SVM (simple feats) | MLP | 1D-CNN | LSTM | GRU |
|---|---|---|---|---|---|
| Body acc | 81.4 | 77.7 ± 0.5 | 88.0 ± 0.6 | 56.0 ± 3.1 | 75.2 ± 3.1 |
| Gyro | 79.6 | 75.8 ± 0.4 | 84.9 ± 1.3 | 55.3 ± 2.4 | 68.3 ± 4.5 |
| Total acc | 90.0 | 86.1 ± 0.5 | 90.9 ± 0.6 | 86.9 ± 3.3 | 90.0 ± 0.7 |
| Body acc + Gyro | 91.4 | 86.2 ± 0.3 | 94.5 ± 0.6 | 59.9 ± 3.0 | 77.4 ± 3.5 |
| Body + Total acc | 90.3 | 89.4 ± 0.3 | 91.5 ± 0.2 | 90.7 ± 0.8 | 90.3 ± 0.6 |
| Gyro + Total acc | 95.4 | 90.5 ± 0.2 | 93.5 ± 0.4 | 90.1 ± 1.2 | 89.4 ± 0.9 |
| All 9 channels | 95.2 | 91.8 ± 0.2 | 93.7 ± 0.4 | 91.8 ± 0.7 | 90.2 ± 0.3 |
| Orientation-invariant (4 ch) | 85.5 | 69.3 ± 0.6 | 94.3 ± 0.1 | 57.4 ± 0.5 | 70.8 ± 1.3 |

## 4. Orientation robustness: accuracy (%) when every test window is rotated by θ

| Model | Training | 0° | 15° | 30° | 45° | 60° | 90° | 120° | 150° | 180° | static @0° | dynamic @0° | static @90° | dynamic @90° |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SVM (simple feats) | Standard training | 95.1 | 92.5 | 85.1 | 75.9 | 63.9 | 43.8 | 33.8 | 31.7 | 31.4 | 93.2 | 97.3 | 39.2 | 49.0 |
| MLP | Standard training | 91.8 | 85.1 | 69.1 | 51.7 | 37.1 | 22.3 | 18.5 | 18.6 | 18.4 | 88.6 | 95.4 | 32.9 | 10.3 |
| 1D-CNN | Standard training | 93.5 | 87.7 | 73.6 | 58.1 | 43.2 | 25.1 | 19.7 | 18.9 | 19.1 | 89.8 | 97.8 | 35.7 | 13.1 |
| LSTM | Standard training | 91.6 | 84.9 | 70.5 | 54.8 | 40.9 | 24.4 | 19.0 | 17.5 | 17.3 | 86.9 | 96.9 | 32.8 | 15.0 |
| GRU | Standard training | 90.1 | 84.2 | 69.3 | 51.7 | 37.9 | 24.7 | 18.7 | 16.3 | 15.3 | 85.7 | 95.0 | 31.5 | 17.1 |
| SVM (simple feats) | + rotation aug (≤30°) | 95.3 | 95.0 | 93.7 | 89.9 | 81.6 | 62.0 | 52.5 | 50.1 | 50.0 | 93.8 | 97.0 | 46.2 | 79.8 |
| MLP | + rotation aug (≤30°) | 92.1 | 89.6 | 85.0 | 76.3 | 60.0 | 29.8 | 21.0 | 19.9 | 19.6 | 87.9 | 96.9 | 36.5 | 22.2 |
| 1D-CNN | + rotation aug (≤30°) | 96.7 | 95.8 | 92.7 | 85.2 | 70.5 | 35.5 | 22.3 | 19.5 | 19.3 | 94.4 | 99.4 | 39.9 | 30.6 |
| LSTM | + rotation aug (≤30°) | 91.7 | 89.1 | 84.1 | 75.8 | 57.9 | 28.3 | 19.8 | 18.8 | 18.8 | 86.8 | 97.2 | 35.9 | 19.7 |
| GRU | + rotation aug (≤30°) | 91.5 | 89.4 | 84.5 | 76.0 | 60.1 | 31.3 | 21.0 | 18.9 | 18.7 | 87.6 | 96.0 | 36.3 | 25.8 |
| SVM (simple feats) | + rotation aug (any angle) | 93.2 | 92.6 | 91.1 | 88.9 | 87.4 | 85.4 | 83.5 | 83.5 | 84.0 | 91.9 | 94.8 | 79.5 | 92.1 |
| MLP | + rotation aug (any angle) | 89.5 | 88.1 | 84.2 | 79.2 | 73.8 | 65.0 | 58.7 | 54.0 | 52.3 | 83.2 | 96.6 | 45.7 | 86.7 |
| 1D-CNN | + rotation aug (any angle) | 93.6 | 93.4 | 92.2 | 89.1 | 86.0 | 80.4 | 77.2 | 75.1 | 74.0 | 89.3 | 98.5 | 65.3 | 97.3 |
| LSTM | + rotation aug (any angle) | 87.6 | 87.4 | 84.2 | 79.1 | 73.4 | 65.7 | 59.5 | 53.0 | 51.6 | 79.5 | 96.7 | 43.6 | 90.6 |
| GRU | + rotation aug (any angle) | 85.0 | 84.9 | 84.2 | 80.0 | 74.1 | 66.3 | 60.6 | 55.7 | 54.1 | 74.7 | 96.5 | 43.1 | 92.4 |
| SVM (simple feats) | Orientation-invariant input | 85.1 | 85.1 | 85.1 | 85.1 | 85.1 | 85.1 | 85.1 | 85.1 | 85.1 | 75.6 | 95.7 | 75.6 | 95.7 |
| MLP | Orientation-invariant input | 70.6 | 70.6 | 70.6 | 70.6 | 70.6 | 70.6 | 70.6 | 70.6 | 70.6 | 52.2 | 91.3 | 52.2 | 91.3 |
| 1D-CNN | Orientation-invariant input | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 89.0 | 99.6 | 89.0 | 99.6 |
| LSTM | Orientation-invariant input | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 63.5 | 34.4 | 96.1 | 34.4 | 96.1 |
| GRU | Orientation-invariant input | 70.7 | 70.7 | 70.7 | 70.7 | 70.7 | 70.7 | 70.7 | 70.7 | 70.7 | 46.4 | 98.0 | 46.4 | 98.0 |

## 5. PAMAP2 (8 subjects, 3 subject-grouped folds): accuracy (%) by train → test placement

### Input: All 9 channels

| Model | Trained on | test hand | test chest | test ankle | mean off-placement |
|---|---|---|---|---|---|
| SVM (simple feats) | hand | 74.8 | 54.0 | 13.9 | 34.0 |
| SVM (simple feats) | chest | 26.2 | 82.7 | 16.4 | 21.3 |
| SVM (simple feats) | ankle | 8.7 | 19.2 | 84.6 | 13.9 |
| SVM (simple feats) | all | 75.0 | 83.2 | 82.3 |  |
| MLP | hand | 66.3 | 37.8 | 16.8 | 27.3 |
| MLP | chest | 29.9 | 76.5 | 19.5 | 24.7 |
| MLP | ankle | 17.8 | 18.4 | 75.3 | 18.1 |
| MLP | all | 70.2 | 73.3 | 70.9 |  |
| 1D-CNN | hand | 66.4 | 46.0 | 22.9 | 34.4 |
| 1D-CNN | chest | 24.8 | 78.9 | 6.5 | 15.7 |
| 1D-CNN | ankle | 17.5 | 18.4 | 66.6 | 17.9 |
| 1D-CNN | all | 69.0 | 76.9 | 68.7 |  |
| LSTM | hand | 68.7 | 36.1 | 14.6 | 25.4 |
| LSTM | chest | 23.4 | 77.4 | 23.3 | 23.4 |
| LSTM | ankle | 13.1 | 18.5 | 74.8 | 15.8 |
| LSTM | all | 72.3 | 77.0 | 66.4 |  |
| GRU | hand | 68.0 | 34.8 | 17.3 | 26.0 |
| GRU | chest | 30.5 | 76.9 | 20.8 | 25.7 |
| GRU | ankle | 18.6 | 18.8 | 77.6 | 18.7 |
| GRU | all | 74.5 | 78.2 | 70.2 |  |

### Input: Orientation-invariant (4 ch)

| Model | Trained on | test hand | test chest | test ankle | mean off-placement |
|---|---|---|---|---|---|
| SVM (simple feats) | hand | 69.3 | 47.6 | 34.8 | 41.2 |
| SVM (simple feats) | chest | 31.7 | 75.0 | 25.7 | 28.7 |
| SVM (simple feats) | ankle | 36.6 | 36.3 | 73.5 | 36.5 |
| SVM (simple feats) | all | 69.5 | 74.5 | 72.7 |  |
| MLP | hand | 59.9 | 39.5 | 37.1 | 38.3 |
| MLP | chest | 30.7 | 69.3 | 24.6 | 27.6 |
| MLP | ankle | 50.6 | 32.1 | 61.6 | 41.3 |
| MLP | all | 64.1 | 60.7 | 64.7 |  |
| 1D-CNN | hand | 71.6 | 69.6 | 36.7 | 53.1 |
| 1D-CNN | chest | 39.9 | 81.9 | 31.7 | 35.8 |
| 1D-CNN | ankle | 37.9 | 29.3 | 74.4 | 33.6 |
| 1D-CNN | all | 71.0 | 80.1 | 70.8 |  |
| LSTM | hand | 61.5 | 43.5 | 36.1 | 39.8 |
| LSTM | chest | 32.7 | 66.9 | 27.3 | 30.0 |
| LSTM | ankle | 31.0 | 18.2 | 55.9 | 24.6 |
| LSTM | all | 63.5 | 65.8 | 70.1 |  |
| GRU | hand | 64.7 | 46.4 | 37.7 | 42.0 |
| GRU | chest | 32.1 | 68.8 | 30.2 | 31.2 |
| GRU | ankle | 33.5 | 20.7 | 58.4 | 27.1 |
| GRU | all | 70.5 | 75.7 | 72.7 |  |

## 6. Check without the test set: 3-fold subject CV on the 21 training subjects

Subject-to-subject spread is large (±2–4 points), so gaps of 1–3 points between the top models are not decisive.

| Model | CV accuracy (%) | CV macro-F1 (%) |
|---|---|---|
| SVM, official 561 features | 92.1 ± 4.0 | 92.1 ± 4.1 |
| SVM, simple features (all 9 ch) | 91.2 ± 3.6 | 91.1 ± 3.7 |
| SVM, simple features (invariant 4 ch) | 77.1 ± 3.7 | 78.1 ± 4.2 |
| 1D-CNN (all 9 ch) | 93.4 ± 3.7 | 93.8 ± 3.6 |
| 1D-CNN + rotation aug ≤30° | 94.4 ± 1.9 | 94.7 ± 2.0 |
| 1D-CNN (invariant 4 ch) | 87.8 ± 2.7 | 88.6 ± 2.6 |

## 7. Inference cost per 2.56 s window (CPU, 1 thread, batch 1)

| Model | Macro-F1 (%) | Stored parameters | MACs / window | CPU latency (ms) |
|---|---|---|---|---|
| SVM, 561 official features (linear) | 96.3 | 3,372 | 3,366 + feature extraction | 0.16 + feature extraction |
| SVM, simple features (RBF) | 95.2 | 392,175 (1743 support vectors × 225) | ≈392,175 + features | 2.84 (incl. features) |
| MLP | 91.8 | 328,838 | 328,448 | 0.03 |
| 1D-CNN | 93.7 | 166,086 | 10,478,336 | 0.24 |
| LSTM | 91.8 | 204,038 | 25,756,416 | 1.09 |
| GRU | 90.2 | 153,222 | 19,317,504 | 2.47 |

