# UCI HAR results from saved window predictions (test)

Each configuration lists the model, input, augmentation, and window length. A full window has 128 samples (2.56 s). Accuracy and macro-F1 are percentages. N counts seeds; deterministic SVM runs use N = 1.

| Configuration | N | Accuracy | Seed SD | Macro-F1 | Static | Dynamic |
|---|---|---|---|---|---|---|
| CNN BGT none 128 | 5 | 93.15 | 0.57 | 93.29 | 89.44 | 97.32 |
| CNN BGT none 32 | 5 | 91.50 | 0.18 | 91.68 | 86.77 | 96.83 |
| CNN BGT none 64 | 5 | 92.52 | 0.42 | 92.68 | 87.71 | 97.94 |
| CNN BGT none 96 | 5 | 92.92 | 0.27 | 93.09 | 88.72 | 97.65 |
| CNN BGT rot30 128 | 5 | 96.86 | 0.42 | 96.92 | 94.55 | 99.45 |
| CNN BGT rotfull 128 | 5 | 93.63 | 0.49 | 93.92 | 89.47 | 98.31 |
| CNN INV none 128 | 5 | 94.03 | 0.13 | 94.29 | 89.00 | 99.70 |
| CNN INV none 32 | 5 | 82.46 | 0.47 | 83.01 | 70.27 | 96.18 |
| CNN INV none 64 | 5 | 89.96 | 0.50 | 90.36 | 81.67 | 99.28 |
| CNN INV none 96 | 5 | 92.54 | 0.27 | 92.85 | 86.45 | 99.39 |
| SVM BGT none 128 | 1 | 95.11 | – | 95.18 | 93.21 | 97.26 |
| SVM BGT none 32 | 1 | 91.28 | – | 91.24 | 90.06 | 92.65 |
| SVM BGT none 64 | 1 | 93.35 | – | 93.42 | 90.64 | 96.40 |
| SVM BGT none 96 | 1 | 94.50 | – | 94.55 | 92.69 | 96.54 |
| SVM INV none 128 | 1 | 85.10 | – | 85.54 | 75.64 | 95.75 |
| SVM561 | 1 | 96.23 | – | 96.33 | 94.17 | 98.56 |

## Simulated rotation

Results average seeds and rotation axes at each angle, then weight all nine angles equally.

| Configuration | 0° | 15° | 30° | 45° | 60° | 90° | 120° | 150° | 180° | Minimum | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN BGT none 128 | 93.15 | 87.09 | 72.67 | 56.69 | 42.23 | 24.62 | 19.39 | 18.14 | 18.24 | 18.14 | 48.03 |
| CNN BGT rot30 128 | 96.86 | 95.80 | 92.51 | 84.79 | 69.42 | 33.99 | 22.32 | 19.41 | 19.27 | 19.27 | 59.37 |
| CNN BGT rotfull 128 | 93.63 | 93.30 | 91.84 | 88.79 | 85.51 | 79.94 | 76.92 | 74.89 | 73.89 | 73.89 | 84.30 |
| CNN INV none 128 | 94.03 | 94.03 | 94.03 | 94.03 | 94.03 | 94.03 | 94.03 | 94.03 | 94.03 | 94.03 | 94.03 |
| CNN INV none 32 | 82.46 | 82.46 | 82.46 | 82.46 | 82.46 | 82.46 | 82.46 | 82.46 | 82.46 | 82.46 | 82.46 |
| CNN INV none 64 | 89.96 | 89.96 | 89.96 | 89.96 | 89.96 | 89.96 | 89.96 | 89.96 | 89.96 | 89.96 | 89.96 |
| CNN INV none 96 | 92.54 | 92.54 | 92.54 | 92.54 | 92.54 | 92.54 | 92.54 | 92.54 | 92.54 | 92.54 | 92.54 |
| SVM BGT none 128 | 95.11 | 92.64 | 85.39 | 75.69 | 64.81 | 43.56 | 33.51 | 31.01 | 31.10 | 31.01 | 61.43 |
| SVM INV none 128 | 85.10 | 85.10 | 85.10 | 85.10 | 85.10 | 85.10 | 85.10 | 85.10 | 85.10 | 85.10 | 85.10 |

## Paired differences

Average correctness across seeds, then weight participants equally. The exploratory 95% intervals use 10,000 paired participant bootstrap samples. Differences are in percentage points.

| Model A | Model B | A minus B | 95% lower bound | 95% upper bound |
|---|---|---|---|---|
| CNN BGT none 128 | SVM561 | -3.35 | -6.59 | -0.43 |
| CNN BGT none 128 | CNN INV none 128 | -1.33 | -8.13 | +3.95 |
| CNN BGT none 128 | SVM BGT none 128 | -2.20 | -5.81 | +0.53 |
| CNN BGT none 128 | SVM INV none 128 | +7.68 | +1.49 | +12.31 |
| CNN BGT none 32 | SVM561 | -5.12 | -9.03 | -1.28 |
| CNN BGT none 32 | CNN BGT none 128 | -1.76 | -3.65 | -0.32 |
| CNN BGT none 32 | CNN INV none 128 | -3.09 | -10.05 | +2.89 |
| CNN BGT none 32 | SVM BGT none 128 | -3.96 | -8.05 | -0.28 |
| CNN BGT none 32 | SVM INV none 128 | +5.92 | -0.26 | +11.07 |
| CNN BGT none 64 | SVM561 | -4.01 | -7.11 | -0.90 |
| CNN BGT none 64 | CNN BGT none 128 | -0.65 | -1.80 | +0.37 |
| CNN BGT none 64 | CNN INV none 128 | -1.98 | -8.22 | +3.33 |
| CNN BGT none 64 | SVM BGT none 128 | -2.85 | -6.07 | +0.08 |
| CNN BGT none 64 | SVM INV none 128 | +7.03 | +1.44 | +11.58 |
| CNN BGT none 96 | SVM561 | -3.59 | -6.42 | -0.70 |
| CNN BGT none 96 | CNN BGT none 128 | -0.24 | -0.99 | +0.64 |
| CNN BGT none 96 | CNN INV none 128 | -1.57 | -7.78 | +3.57 |
| CNN BGT none 96 | SVM BGT none 128 | -2.44 | -5.47 | +0.25 |
| CNN BGT none 96 | SVM INV none 128 | +7.44 | +1.90 | +11.87 |
| CNN BGT rot30 128 | SVM561 | +0.66 | -0.41 | +1.74 |
| CNN BGT rot30 128 | CNN BGT none 128 | +4.01 | +0.76 | +7.88 |
| CNN BGT rot30 128 | CNN INV none 128 | +2.68 | -0.52 | +5.02 |
| CNN BGT rot30 128 | SVM BGT none 128 | +1.81 | +0.45 | +3.41 |
| CNN BGT rot30 128 | SVM INV none 128 | +11.69 | +8.89 | +14.12 |
| CNN BGT rotfull 128 | SVM561 | -2.72 | -5.40 | -0.44 |
| CNN BGT rotfull 128 | CNN BGT none 128 | +0.64 | -3.41 | +5.22 |
| CNN BGT rotfull 128 | CNN INV none 128 | -0.69 | -3.94 | +2.13 |
| CNN BGT rotfull 128 | SVM BGT none 128 | -1.56 | -4.23 | +0.68 |
| CNN BGT rotfull 128 | SVM INV none 128 | +8.32 | +5.58 | +10.80 |
| CNN INV none 128 | SVM561 | -2.02 | -4.69 | +1.76 |
| CNN INV none 128 | CNN BGT none 128 | +1.33 | -3.95 | +8.13 |
| CNN INV none 128 | SVM BGT none 128 | -0.87 | -3.97 | +2.61 |
| CNN INV none 128 | SVM INV none 128 | +9.01 | +7.58 | +10.41 |
| CNN INV none 32 | SVM561 | -13.49 | -16.35 | -9.21 |
| CNN INV none 32 | CNN BGT none 128 | -10.14 | -15.55 | -2.81 |
| CNN INV none 32 | CNN INV none 128 | -11.47 | -12.94 | -10.15 |
| CNN INV none 32 | SVM BGT none 128 | -12.33 | -15.54 | -8.34 |
| CNN INV none 32 | SVM INV none 128 | -2.46 | -4.04 | -0.82 |
| CNN INV none 64 | SVM561 | -6.07 | -8.92 | -1.66 |
| CNN INV none 64 | CNN BGT none 128 | -2.72 | -8.12 | +4.70 |
| CNN INV none 64 | CNN INV none 128 | -4.05 | -4.96 | -3.12 |
| CNN INV none 64 | SVM BGT none 128 | -4.92 | -8.07 | -0.80 |
| CNN INV none 64 | SVM INV none 128 | +4.96 | +3.29 | +6.70 |
| CNN INV none 96 | SVM561 | -3.52 | -6.20 | +0.54 |
| CNN INV none 96 | CNN BGT none 128 | -0.17 | -5.28 | +6.91 |
| CNN INV none 96 | CNN INV none 128 | -1.50 | -2.13 | -0.92 |
| CNN INV none 96 | SVM BGT none 128 | -2.37 | -5.41 | +1.38 |
| CNN INV none 96 | SVM INV none 128 | +7.51 | +6.13 | +8.94 |
| SVM BGT none 128 | SVM561 | -1.16 | -2.31 | -0.11 |
| SVM BGT none 128 | CNN BGT none 128 | +2.20 | -0.53 | +5.81 |
| SVM BGT none 128 | CNN INV none 128 | +0.87 | -2.61 | +3.97 |
| SVM BGT none 128 | SVM INV none 128 | +9.88 | +6.98 | +12.41 |
| SVM BGT none 32 | SVM561 | -5.09 | -6.60 | -3.77 |
| SVM BGT none 32 | CNN BGT none 128 | -1.73 | -4.05 | +0.66 |
| SVM BGT none 32 | CNN INV none 128 | -3.06 | -8.04 | +0.47 |
| SVM BGT none 32 | SVM BGT none 128 | -3.93 | -5.89 | -2.24 |
| SVM BGT none 32 | SVM INV none 128 | +5.94 | +1.57 | +8.94 |
| SVM BGT none 64 | SVM561 | -2.93 | -3.97 | -1.95 |
| SVM BGT none 64 | CNN BGT none 128 | +0.43 | -2.30 | +4.01 |
| SVM BGT none 64 | CNN INV none 128 | -0.90 | -4.31 | +2.06 |
| SVM BGT none 64 | SVM BGT none 128 | -1.77 | -2.07 | -1.48 |
| SVM BGT none 64 | SVM INV none 128 | +8.11 | +5.23 | +10.60 |
| SVM BGT none 96 | SVM561 | -1.80 | -3.18 | -0.60 |
| SVM BGT none 96 | CNN BGT none 128 | +1.55 | -1.49 | +5.38 |
| SVM BGT none 96 | CNN INV none 128 | +0.22 | -3.04 | +2.90 |
| SVM BGT none 96 | SVM BGT none 128 | -0.65 | -1.57 | +0.08 |
| SVM BGT none 96 | SVM INV none 128 | +9.23 | +6.51 | +11.58 |
| SVM INV none 128 | SVM561 | -11.03 | -13.40 | -7.77 |
| SVM INV none 128 | CNN BGT none 128 | -7.68 | -12.31 | -1.49 |
| SVM INV none 128 | CNN INV none 128 | -9.01 | -10.41 | -7.58 |
| SVM INV none 128 | SVM BGT none 128 | -9.88 | -12.41 | -6.98 |
| SVM561 | CNN BGT none 128 | +3.35 | +0.43 | +6.59 |
| SVM561 | CNN INV none 128 | +2.02 | -1.76 | +4.69 |
| SVM561 | SVM BGT none 128 | +1.16 | +0.11 | +2.31 |
| SVM561 | SVM INV none 128 | +11.03 | +7.77 | +13.40 |

## Single-thread CPU latency

Values are median and 95th percentile in milliseconds. Total timing starts with a preprocessed sensor window. SVM classification includes scaling. The feature extraction time for the official 561 features was unavailable. Timings depend on hardware and implementation. See results/cost.json for the operation counts and benchmark details.

| Configuration | Platform | Preprocessing | Classification | Total |
|---|---|---|---|---|
| CNN BGT none 128 | x86_64 | 0.027 / 0.027 | 0.676 / 0.711 | 0.734 / 0.771 |
| CNN BGT none 32 | x86_64 | 0.024 / 0.025 | 0.522 / 0.559 | 0.574 / 0.608 |
| CNN BGT none 64 | x86_64 | 0.025 / 0.026 | 0.558 / 0.570 | 0.616 / 0.630 |
| CNN BGT none 96 | x86_64 | 0.026 / 0.027 | 0.601 / 0.641 | 0.658 / 0.672 |
| CNN BGT rot30 128 | x86_64 | 0.028 / 0.028 | 0.681 / 0.734 | 0.732 / 0.748 |
| CNN BGT rotfull 128 | x86_64 | 0.028 / 0.028 | 0.678 / 0.707 | 0.731 / 0.761 |
| CNN INV none 128 | x86_64 | 0.098 / 0.100 | 0.670 / 0.930 | 0.829 / 1.154 |
| CNN INV none 32 | x86_64 | 0.087 / 0.092 | 0.524 / 0.603 | 0.772 / 1.417 |
| CNN INV none 64 | x86_64 | 0.093 / 0.095 | 0.563 / 1.012 | 0.724 / 1.543 |
| CNN INV none 96 | x86_64 | 0.104 / 0.133 | 0.651 / 0.764 | 0.797 / 0.885 |
| SVM BGT none 128 | arm64 | 1.448 / 1.500 | 0.197 / 0.202 | 1.690 / 1.718 |
| SVM BGT none 32 | arm64 | 1.294 / 1.388 | 0.251 / 0.256 | 1.610 / 1.626 |
| SVM BGT none 64 | arm64 | 1.342 / 1.358 | 0.222 / 0.226 | 1.617 / 1.648 |
| SVM BGT none 96 | arm64 | 1.375 / 1.398 | 0.207 / 0.212 | 1.639 / 1.674 |
| SVM INV none 128 | arm64 | 0.473 / 0.480 | 0.190 / 0.195 | 0.673 / 0.680 |
| SVM561 | arm64 | – | 0.057 / 0.061 | – |

## Cross-validation on training participants

CNN scores average two seeds within each fold. SVM regularization is selected within each training fold. Standard deviations are across three folds.

| Model | Accuracy | Fold SD | Macro-F1 | Fold SD |
|---|---|---|---|---|
| CNN_BGT_none | 93.47 | 4.24 | 93.83 | 4.20 |
| CNN_INV_none | 88.73 | 1.47 | 89.55 | 1.33 |
| SVM_BGT_none | 91.64 | 3.68 | 91.57 | 3.83 |
| SVM561_561_none | 92.00 | 3.66 | 91.96 | 3.85 |
| SVM_INV_none | 77.11 | 3.87 | 78.14 | 4.43 |
| CNN_BGT_rot30 | 94.29 | 2.51 | 94.56 | 2.55 |
| CNN_BGT_rotfull | 92.06 | 0.77 | 92.45 | 0.78 |

## Static and dynamic classes

| Model | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| CNN BGT none 128 | Walking | 99.67 | 97.58 | 98.61 |
| CNN BGT none 128 | Upstairs | 97.39 | 96.01 | 96.69 |
| CNN BGT none 128 | Downstairs | 95.99 | 98.48 | 97.18 |
| CNN BGT none 128 | Sitting | 80.30 | 83.54 | 81.86 |
| CNN BGT none 128 | Standing | 87.01 | 84.21 | 85.58 |
| CNN BGT none 128 | Lying | 99.59 | 100.00 | 99.80 |
| CNN BGT none 32 | Walking | 99.54 | 96.57 | 98.03 |
| CNN BGT none 32 | Upstairs | 96.82 | 95.41 | 96.10 |
| CNN BGT none 32 | Downstairs | 94.67 | 98.71 | 96.65 |
| CNN BGT none 32 | Sitting | 76.79 | 79.76 | 78.24 |
| CNN BGT none 32 | Standing | 82.87 | 79.89 | 81.34 |
| CNN BGT none 32 | Lying | 99.37 | 100.00 | 99.68 |
| CNN BGT none 64 | Walking | 99.76 | 99.07 | 99.41 |
| CNN BGT none 64 | Upstairs | 97.43 | 96.05 | 96.73 |
| CNN BGT none 64 | Downstairs | 96.26 | 98.71 | 97.47 |
| CNN BGT none 64 | Sitting | 78.79 | 80.77 | 79.77 |
| CNN BGT none 64 | Standing | 84.17 | 81.69 | 82.89 |
| CNN BGT none 64 | Lying | 99.59 | 100.00 | 99.80 |
| CNN BGT none 96 | Walking | 99.84 | 98.59 | 99.21 |
| CNN BGT none 96 | Upstairs | 97.96 | 96.14 | 97.02 |
| CNN BGT none 96 | Downstairs | 96.86 | 98.24 | 97.54 |
| CNN BGT none 96 | Sitting | 79.27 | 82.40 | 80.79 |
| CNN BGT none 96 | Standing | 85.51 | 83.16 | 84.32 |
| CNN BGT none 96 | Lying | 99.30 | 100.00 | 99.65 |
| CNN BGT rot30 128 | Walking | 99.96 | 99.68 | 99.82 |
| CNN BGT rot30 128 | Upstairs | 98.91 | 99.53 | 99.22 |
| CNN BGT rot30 128 | Downstairs | 99.19 | 99.10 | 99.14 |
| CNN BGT rot30 128 | Sitting | 95.38 | 86.97 | 90.94 |
| CNN BGT rot30 128 | Standing | 89.42 | 96.05 | 92.59 |
| CNN BGT rot30 128 | Lying | 99.63 | 100.00 | 99.81 |
| CNN BGT rotfull 128 | Walking | 96.56 | 99.40 | 97.96 |
| CNN BGT rotfull 128 | Upstairs | 98.86 | 96.26 | 97.54 |
| CNN BGT rotfull 128 | Downstairs | 99.86 | 99.33 | 99.59 |
| CNN BGT rotfull 128 | Sitting | 96.44 | 78.94 | 86.79 |
| CNN BGT rotfull 128 | Standing | 78.55 | 97.93 | 87.17 |
| CNN BGT rotfull 128 | Lying | 98.50 | 90.73 | 94.45 |
| CNN INV none 128 | Walking | 99.64 | 99.68 | 99.66 |
| CNN INV none 128 | Upstairs | 99.75 | 99.49 | 99.62 |
| CNN INV none 128 | Downstairs | 99.76 | 99.95 | 99.86 |
| CNN INV none 128 | Sitting | 86.98 | 83.95 | 85.43 |
| CNN INV none 128 | Standing | 87.87 | 93.91 | 90.79 |
| CNN INV none 128 | Lying | 92.09 | 88.75 | 90.38 |
| CNN INV none 32 | Walking | 96.10 | 97.14 | 96.61 |
| CNN INV none 32 | Upstairs | 94.82 | 95.41 | 95.11 |
| CNN INV none 32 | Downstairs | 97.54 | 95.90 | 96.71 |
| CNN INV none 32 | Sitting | 67.31 | 60.57 | 63.70 |
| CNN INV none 32 | Standing | 69.56 | 82.33 | 75.40 |
| CNN INV none 32 | Lying | 74.26 | 67.19 | 70.51 |
| CNN INV none 64 | Walking | 99.72 | 98.71 | 99.21 |
| CNN INV none 64 | Upstairs | 98.53 | 99.70 | 99.11 |
| CNN INV none 64 | Downstairs | 99.53 | 99.48 | 99.50 |
| CNN INV none 64 | Sitting | 79.66 | 73.93 | 76.67 |
| CNN INV none 64 | Standing | 80.53 | 89.29 | 84.67 |
| CNN INV none 64 | Lying | 84.87 | 81.19 | 82.98 |
| CNN INV none 96 | Walking | 99.76 | 99.07 | 99.41 |
| CNN INV none 96 | Upstairs | 99.12 | 99.49 | 99.30 |
| CNN INV none 96 | Downstairs | 99.29 | 99.67 | 99.48 |
| CNN INV none 96 | Sitting | 85.34 | 80.00 | 82.57 |
| CNN INV none 96 | Standing | 84.60 | 91.39 | 87.86 |
| CNN INV none 96 | Lying | 89.51 | 87.45 | 88.45 |
| SVM BGT none 128 | Walking | 94.82 | 99.60 | 97.15 |
| SVM BGT none 128 | Upstairs | 98.25 | 95.12 | 96.66 |
| SVM BGT none 128 | Downstairs | 99.27 | 96.90 | 98.07 |
| SVM BGT none 128 | Sitting | 90.44 | 88.59 | 89.51 |
| SVM BGT none 128 | Standing | 90.43 | 90.60 | 90.52 |
| SVM BGT none 128 | Lying | 98.35 | 100.00 | 99.17 |
| SVM BGT none 32 | Walking | 91.41 | 94.35 | 92.86 |
| SVM BGT none 32 | Upstairs | 95.30 | 90.45 | 92.81 |
| SVM BGT none 32 | Downstairs | 91.36 | 93.10 | 92.22 |
| SVM BGT none 32 | Sitting | 86.05 | 81.67 | 83.80 |
| SVM BGT none 32 | Standing | 83.99 | 87.78 | 85.85 |
| SVM BGT none 32 | Lying | 99.81 | 100.00 | 99.91 |
| SVM BGT none 64 | Walking | 94.39 | 98.39 | 96.35 |
| SVM BGT none 64 | Upstairs | 98.23 | 94.06 | 96.10 |
| SVM BGT none 64 | Downstairs | 96.90 | 96.67 | 96.78 |
| SVM BGT none 64 | Sitting | 86.81 | 83.10 | 84.91 |
| SVM BGT none 64 | Standing | 85.74 | 88.16 | 86.93 |
| SVM BGT none 64 | Lying | 98.90 | 100.00 | 99.44 |
| SVM BGT none 96 | Walking | 94.94 | 98.39 | 96.63 |
| SVM BGT none 96 | Upstairs | 97.15 | 94.06 | 95.58 |
| SVM BGT none 96 | Downstairs | 97.84 | 97.14 | 97.49 |
| SVM BGT none 96 | Sitting | 90.23 | 86.56 | 88.36 |
| SVM BGT none 96 | Standing | 88.81 | 90.98 | 89.88 |
| SVM BGT none 96 | Lying | 98.71 | 100.00 | 99.35 |
| SVM INV none 128 | Walking | 93.28 | 97.98 | 95.58 |
| SVM INV none 128 | Upstairs | 97.11 | 92.78 | 94.90 |
| SVM INV none 128 | Downstairs | 97.36 | 96.43 | 96.89 |
| SVM INV none 128 | Sitting | 68.12 | 67.01 | 67.56 |
| SVM INV none 128 | Standing | 79.45 | 87.22 | 83.15 |
| SVM INV none 128 | Lying | 78.50 | 72.07 | 75.15 |
| SVM561 | Walking | 97.24 | 99.60 | 98.41 |
| SVM561 | Upstairs | 98.08 | 97.45 | 97.76 |
| SVM561 | Downstairs | 100.00 | 98.57 | 99.28 |
| SVM561 | Sitting | 96.38 | 86.76 | 91.32 |
| SVM561 | Standing | 87.78 | 97.18 | 92.24 |
| SVM561 | Lying | 100.00 | 97.95 | 98.97 |

## Accuracy by participant

| Model | Participant | Windows | Accuracy |
|---|---|---|---|
| CNN BGT none 128 | 2 | 302 | 92.78 |
| CNN BGT none 128 | 4 | 317 | 91.67 |
| CNN BGT none 128 | 9 | 288 | 84.31 |
| CNN BGT none 128 | 10 | 294 | 71.77 |
| CNN BGT none 128 | 12 | 320 | 97.38 |
| CNN BGT none 128 | 13 | 327 | 99.94 |
| CNN BGT none 128 | 18 | 364 | 100.00 |
| CNN BGT none 128 | 20 | 354 | 99.55 |
| CNN BGT none 128 | 24 | 381 | 95.96 |
| CNN BGT none 32 | 2 | 302 | 89.60 |
| CNN BGT none 32 | 4 | 317 | 83.34 |
| CNN BGT none 32 | 9 | 288 | 81.81 |
| CNN BGT none 32 | 10 | 294 | 70.75 |
| CNN BGT none 32 | 12 | 320 | 96.37 |
| CNN BGT none 32 | 13 | 327 | 99.57 |
| CNN BGT none 32 | 18 | 364 | 99.56 |
| CNN BGT none 32 | 20 | 354 | 99.38 |
| CNN BGT none 32 | 24 | 381 | 97.11 |
| CNN BGT none 64 | 2 | 302 | 91.06 |
| CNN BGT none 64 | 4 | 317 | 87.32 |
| CNN BGT none 64 | 9 | 288 | 83.06 |
| CNN BGT none 64 | 10 | 294 | 73.88 |
| CNN BGT none 64 | 12 | 320 | 96.56 |
| CNN BGT none 64 | 13 | 327 | 99.94 |
| CNN BGT none 64 | 18 | 364 | 100.00 |
| CNN BGT none 64 | 20 | 354 | 99.44 |
| CNN BGT none 64 | 24 | 381 | 96.22 |
| CNN BGT none 96 | 2 | 302 | 91.66 |
| CNN BGT none 96 | 4 | 317 | 89.65 |
| CNN BGT none 96 | 9 | 288 | 83.06 |
| CNN BGT none 96 | 10 | 294 | 74.35 |
| CNN BGT none 96 | 12 | 320 | 96.62 |
| CNN BGT none 96 | 13 | 327 | 99.88 |
| CNN BGT none 96 | 18 | 364 | 100.00 |
| CNN BGT none 96 | 20 | 354 | 99.72 |
| CNN BGT none 96 | 24 | 381 | 96.27 |
| CNN BGT rot30 128 | 2 | 302 | 96.82 |
| CNN BGT rot30 128 | 4 | 317 | 96.59 |
| CNN BGT rot30 128 | 9 | 288 | 93.12 |
| CNN BGT rot30 128 | 10 | 294 | 88.57 |
| CNN BGT rot30 128 | 12 | 320 | 95.81 |
| CNN BGT rot30 128 | 13 | 327 | 99.88 |
| CNN BGT rot30 128 | 18 | 364 | 99.73 |
| CNN BGT rot30 128 | 20 | 354 | 99.49 |
| CNN BGT rot30 128 | 24 | 381 | 99.42 |
| CNN BGT rotfull 128 | 2 | 302 | 98.21 |
| CNN BGT rotfull 128 | 4 | 317 | 93.82 |
| CNN BGT rotfull 128 | 9 | 288 | 80.07 |
| CNN BGT rotfull 128 | 10 | 294 | 87.07 |
| CNN BGT rotfull 128 | 12 | 320 | 88.06 |
| CNN BGT rotfull 128 | 13 | 327 | 98.65 |
| CNN BGT rotfull 128 | 18 | 364 | 98.85 |
| CNN BGT rotfull 128 | 20 | 354 | 95.59 |
| CNN BGT rotfull 128 | 24 | 381 | 98.74 |
| CNN INV none 128 | 2 | 302 | 96.03 |
| CNN INV none 128 | 4 | 317 | 93.00 |
| CNN INV none 128 | 9 | 288 | 88.06 |
| CNN INV none 128 | 10 | 294 | 96.87 |
| CNN INV none 128 | 12 | 320 | 89.06 |
| CNN INV none 128 | 13 | 327 | 96.64 |
| CNN INV none 128 | 18 | 364 | 93.19 |
| CNN INV none 128 | 20 | 354 | 94.69 |
| CNN INV none 128 | 24 | 381 | 97.80 |
| CNN INV none 32 | 2 | 302 | 84.04 |
| CNN INV none 32 | 4 | 317 | 80.95 |
| CNN INV none 32 | 9 | 288 | 78.26 |
| CNN INV none 32 | 10 | 294 | 87.28 |
| CNN INV none 32 | 12 | 320 | 79.94 |
| CNN INV none 32 | 13 | 327 | 85.32 |
| CNN INV none 32 | 18 | 364 | 83.85 |
| CNN INV none 32 | 20 | 354 | 78.93 |
| CNN INV none 32 | 24 | 381 | 83.57 |
| CNN INV none 64 | 2 | 302 | 89.40 |
| CNN INV none 64 | 4 | 317 | 88.83 |
| CNN INV none 64 | 9 | 288 | 83.89 |
| CNN INV none 64 | 10 | 294 | 95.44 |
| CNN INV none 64 | 12 | 320 | 86.56 |
| CNN INV none 64 | 13 | 327 | 93.09 |
| CNN INV none 64 | 18 | 364 | 88.24 |
| CNN INV none 64 | 20 | 354 | 90.00 |
| CNN INV none 64 | 24 | 381 | 93.44 |
| CNN INV none 96 | 2 | 302 | 92.65 |
| CNN INV none 96 | 4 | 317 | 90.85 |
| CNN INV none 96 | 9 | 288 | 86.53 |
| CNN INV none 96 | 10 | 294 | 96.60 |
| CNN INV none 96 | 12 | 320 | 88.06 |
| CNN INV none 96 | 13 | 327 | 95.84 |
| CNN INV none 96 | 18 | 364 | 92.75 |
| CNN INV none 96 | 20 | 354 | 92.71 |
| CNN INV none 96 | 24 | 381 | 95.85 |
| SVM BGT none 128 | 2 | 302 | 95.36 |
| SVM BGT none 128 | 4 | 317 | 96.21 |
| SVM BGT none 128 | 9 | 288 | 86.11 |
| SVM BGT none 128 | 10 | 294 | 86.39 |
| SVM BGT none 128 | 12 | 320 | 97.81 |
| SVM BGT none 128 | 13 | 327 | 97.55 |
| SVM BGT none 128 | 18 | 364 | 98.35 |
| SVM BGT none 128 | 20 | 354 | 97.18 |
| SVM BGT none 128 | 24 | 381 | 98.16 |
| SVM BGT none 32 | 2 | 302 | 95.36 |
| SVM BGT none 32 | 4 | 317 | 91.17 |
| SVM BGT none 32 | 9 | 288 | 81.94 |
| SVM BGT none 32 | 10 | 294 | 76.19 |
| SVM BGT none 32 | 12 | 320 | 93.12 |
| SVM BGT none 32 | 13 | 327 | 94.80 |
| SVM BGT none 32 | 18 | 364 | 93.68 |
| SVM BGT none 32 | 20 | 354 | 94.35 |
| SVM BGT none 32 | 24 | 381 | 97.11 |
| SVM BGT none 64 | 2 | 302 | 93.38 |
| SVM BGT none 64 | 4 | 317 | 94.01 |
| SVM BGT none 64 | 9 | 288 | 85.07 |
| SVM BGT none 64 | 10 | 294 | 84.69 |
| SVM BGT none 64 | 12 | 320 | 95.31 |
| SVM BGT none 64 | 13 | 327 | 95.41 |
| SVM BGT none 64 | 18 | 364 | 96.98 |
| SVM BGT none 64 | 20 | 354 | 95.76 |
| SVM BGT none 64 | 24 | 381 | 96.59 |
| SVM BGT none 96 | 2 | 302 | 95.03 |
| SVM BGT none 96 | 4 | 317 | 96.53 |
| SVM BGT none 96 | 9 | 288 | 84.38 |
| SVM BGT none 96 | 10 | 294 | 86.39 |
| SVM BGT none 96 | 12 | 320 | 94.06 |
| SVM BGT none 96 | 13 | 327 | 97.55 |
| SVM BGT none 96 | 18 | 364 | 98.08 |
| SVM BGT none 96 | 20 | 354 | 96.33 |
| SVM BGT none 96 | 24 | 381 | 98.95 |
| SVM INV none 128 | 2 | 302 | 87.09 |
| SVM INV none 128 | 4 | 317 | 82.02 |
| SVM INV none 128 | 9 | 288 | 77.08 |
| SVM INV none 128 | 10 | 294 | 85.71 |
| SVM INV none 128 | 12 | 320 | 83.44 |
| SVM INV none 128 | 13 | 327 | 89.30 |
| SVM INV none 128 | 18 | 364 | 86.54 |
| SVM INV none 128 | 20 | 354 | 82.77 |
| SVM INV none 128 | 24 | 381 | 90.29 |
| SVM561 | 2 | 302 | 98.68 |
| SVM561 | 4 | 317 | 96.85 |
| SVM561 | 9 | 288 | 90.28 |
| SVM561 | 10 | 294 | 85.37 |
| SVM561 | 12 | 320 | 96.88 |
| SVM561 | 13 | 327 | 99.39 |
| SVM561 | 18 | 364 | 98.63 |
| SVM561 | 20 | 354 | 97.74 |
| SVM561 | 24 | 381 | 99.74 |

## Confusion matrices (row percentages)

| Model | True class | Walking | Upstairs | Downstairs | Sitting | Standing | Lying |
|---|---|---|---|---|---|---|---|
| CNN BGT none 128 | Walking | 97.58 | 0.00 | 1.37 | 1.05 | 0.00 | 0.00 |
| CNN BGT none 128 | Upstairs | 0.00 | 96.01 | 2.34 | 1.66 | 0.00 | 0.00 |
| CNN BGT none 128 | Downstairs | 0.38 | 0.14 | 98.48 | 1.00 | 0.00 | 0.00 |
| CNN BGT none 128 | Sitting | 0.00 | 2.36 | 0.00 | 83.54 | 13.65 | 0.45 |
| CNN BGT none 128 | Standing | 0.00 | 0.00 | 0.00 | 15.79 | 84.21 | 0.00 |
| CNN BGT none 128 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| CNN BGT none 32 | Walking | 96.57 | 0.52 | 1.94 | 0.97 | 0.00 | 0.00 |
| CNN BGT none 32 | Upstairs | 0.04 | 95.41 | 2.93 | 1.61 | 0.00 | 0.00 |
| CNN BGT none 32 | Downstairs | 0.43 | 0.81 | 98.71 | 0.05 | 0.00 | 0.00 |
| CNN BGT none 32 | Sitting | 0.00 | 1.63 | 0.00 | 79.76 | 17.92 | 0.69 |
| CNN BGT none 32 | Standing | 0.04 | 0.19 | 0.00 | 19.89 | 79.89 | 0.00 |
| CNN BGT none 32 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| CNN BGT none 64 | Walking | 99.07 | 0.16 | 0.77 | 0.00 | 0.00 | 0.00 |
| CNN BGT none 64 | Upstairs | 0.17 | 96.05 | 2.63 | 1.15 | 0.00 | 0.00 |
| CNN BGT none 64 | Downstairs | 0.10 | 0.24 | 98.71 | 0.95 | 0.00 | 0.00 |
| CNN BGT none 64 | Sitting | 0.00 | 2.08 | 0.00 | 80.77 | 16.70 | 0.45 |
| CNN BGT none 64 | Standing | 0.00 | 0.00 | 0.00 | 18.31 | 81.69 | 0.00 |
| CNN BGT none 64 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| CNN BGT none 96 | Walking | 98.59 | 0.12 | 0.40 | 0.89 | 0.00 | 0.00 |
| CNN BGT none 96 | Upstairs | 0.08 | 96.14 | 2.42 | 1.36 | 0.00 | 0.00 |
| CNN BGT none 96 | Downstairs | 0.10 | 0.29 | 98.24 | 1.38 | 0.00 | 0.00 |
| CNN BGT none 96 | Sitting | 0.00 | 1.55 | 0.00 | 82.40 | 15.27 | 0.77 |
| CNN BGT none 96 | Standing | 0.00 | 0.04 | 0.00 | 16.80 | 83.16 | 0.00 |
| CNN BGT none 96 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| CNN BGT rot30 128 | Walking | 99.68 | 0.04 | 0.28 | 0.00 | 0.00 | 0.00 |
| CNN BGT rot30 128 | Upstairs | 0.04 | 99.53 | 0.42 | 0.00 | 0.00 | 0.00 |
| CNN BGT rot30 128 | Downstairs | 0.00 | 0.90 | 99.10 | 0.00 | 0.00 | 0.00 |
| CNN BGT rot30 128 | Sitting | 0.00 | 0.24 | 0.00 | 86.97 | 12.38 | 0.41 |
| CNN BGT rot30 128 | Standing | 0.00 | 0.00 | 0.00 | 3.95 | 96.05 | 0.00 |
| CNN BGT rot30 128 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| CNN BGT rotfull 128 | Walking | 99.40 | 0.48 | 0.12 | 0.00 | 0.00 | 0.00 |
| CNN BGT rotfull 128 | Upstairs | 3.74 | 96.26 | 0.00 | 0.00 | 0.00 | 0.00 |
| CNN BGT rotfull 128 | Downstairs | 0.00 | 0.67 | 99.33 | 0.00 | 0.00 | 0.00 |
| CNN BGT rotfull 128 | Sitting | 0.00 | 0.00 | 0.00 | 78.94 | 19.80 | 1.26 |
| CNN BGT rotfull 128 | Standing | 0.00 | 0.00 | 0.00 | 1.84 | 97.93 | 0.23 |
| CNN BGT rotfull 128 | Lying | 0.00 | 0.00 | 0.00 | 0.86 | 8.42 | 90.73 |
| CNN INV none 128 | Walking | 99.68 | 0.20 | 0.12 | 0.00 | 0.00 | 0.00 |
| CNN INV none 128 | Upstairs | 0.38 | 99.49 | 0.08 | 0.04 | 0.00 | 0.00 |
| CNN INV none 128 | Downstairs | 0.00 | 0.05 | 99.95 | 0.00 | 0.00 | 0.00 |
| CNN INV none 128 | Sitting | 0.00 | 0.00 | 0.00 | 83.95 | 9.74 | 6.31 |
| CNN INV none 128 | Standing | 0.00 | 0.00 | 0.00 | 4.21 | 93.91 | 1.88 |
| CNN INV none 128 | Lying | 0.00 | 0.00 | 0.00 | 7.30 | 3.95 | 88.75 |
| CNN INV none 32 | Walking | 97.14 | 2.46 | 0.40 | 0.00 | 0.00 | 0.00 |
| CNN INV none 32 | Upstairs | 2.89 | 95.41 | 1.66 | 0.00 | 0.04 | 0.00 |
| CNN INV none 32 | Downstairs | 1.38 | 2.71 | 95.90 | 0.00 | 0.00 | 0.00 |
| CNN INV none 32 | Sitting | 0.00 | 0.00 | 0.00 | 60.57 | 21.83 | 17.60 |
| CNN INV none 32 | Standing | 0.04 | 0.19 | 0.08 | 10.00 | 82.33 | 7.37 |
| CNN INV none 32 | Lying | 0.00 | 0.00 | 0.00 | 17.09 | 15.72 | 67.19 |
| CNN INV none 64 | Walking | 98.71 | 0.97 | 0.28 | 0.00 | 0.04 | 0.00 |
| CNN INV none 64 | Upstairs | 0.17 | 99.70 | 0.13 | 0.00 | 0.00 | 0.00 |
| CNN INV none 64 | Downstairs | 0.10 | 0.43 | 99.48 | 0.00 | 0.00 | 0.00 |
| CNN INV none 64 | Sitting | 0.00 | 0.00 | 0.00 | 73.93 | 15.11 | 10.96 |
| CNN INV none 64 | Standing | 0.04 | 0.08 | 0.00 | 6.09 | 89.29 | 4.51 |
| CNN INV none 64 | Lying | 0.00 | 0.00 | 0.00 | 11.25 | 7.56 | 81.19 |
| CNN INV none 96 | Walking | 99.07 | 0.56 | 0.36 | 0.00 | 0.00 | 0.00 |
| CNN INV none 96 | Upstairs | 0.25 | 99.49 | 0.25 | 0.00 | 0.00 | 0.00 |
| CNN INV none 96 | Downstairs | 0.00 | 0.33 | 99.67 | 0.00 | 0.00 | 0.00 |
| CNN INV none 96 | Sitting | 0.00 | 0.00 | 0.00 | 80.00 | 12.46 | 7.54 |
| CNN INV none 96 | Standing | 0.00 | 0.00 | 0.00 | 5.19 | 91.39 | 3.42 |
| CNN INV none 96 | Lying | 0.00 | 0.00 | 0.00 | 7.45 | 5.10 | 87.45 |
| SVM BGT none 128 | Walking | 99.60 | 0.00 | 0.40 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 128 | Upstairs | 4.67 | 95.12 | 0.21 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 128 | Downstairs | 1.19 | 1.90 | 96.90 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 128 | Sitting | 0.00 | 0.00 | 0.00 | 88.59 | 10.39 | 1.02 |
| SVM BGT none 128 | Standing | 0.00 | 0.00 | 0.00 | 8.65 | 90.60 | 0.75 |
| SVM BGT none 128 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| SVM BGT none 32 | Walking | 94.35 | 1.21 | 4.44 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 32 | Upstairs | 6.37 | 90.45 | 3.18 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 32 | Downstairs | 3.33 | 3.57 | 93.10 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 32 | Sitting | 0.00 | 0.00 | 0.00 | 81.67 | 18.13 | 0.20 |
| SVM BGT none 32 | Standing | 0.00 | 0.00 | 0.00 | 12.22 | 87.78 | 0.00 |
| SVM BGT none 32 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| SVM BGT none 64 | Walking | 98.39 | 0.20 | 1.41 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 64 | Upstairs | 4.67 | 94.06 | 1.27 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 64 | Downstairs | 1.67 | 1.67 | 96.67 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 64 | Sitting | 0.00 | 0.00 | 0.00 | 83.10 | 15.89 | 1.02 |
| SVM BGT none 64 | Standing | 0.00 | 0.00 | 0.00 | 11.65 | 88.16 | 0.19 |
| SVM BGT none 64 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| SVM BGT none 96 | Walking | 98.39 | 0.40 | 1.21 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 96 | Upstairs | 5.31 | 94.06 | 0.64 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 96 | Downstairs | 0.24 | 2.62 | 97.14 | 0.00 | 0.00 | 0.00 |
| SVM BGT none 96 | Sitting | 0.00 | 0.00 | 0.00 | 86.56 | 12.42 | 1.02 |
| SVM BGT none 96 | Standing | 0.00 | 0.00 | 0.00 | 8.65 | 90.98 | 0.38 |
| SVM BGT none 96 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| SVM INV none 128 | Walking | 97.98 | 1.01 | 1.01 | 0.00 | 0.00 | 0.00 |
| SVM INV none 128 | Upstairs | 5.94 | 92.78 | 1.27 | 0.00 | 0.00 | 0.00 |
| SVM INV none 128 | Downstairs | 1.67 | 1.90 | 96.43 | 0.00 | 0.00 | 0.00 |
| SVM INV none 128 | Sitting | 0.00 | 0.00 | 0.00 | 67.01 | 16.09 | 16.90 |
| SVM INV none 128 | Standing | 0.00 | 0.00 | 0.00 | 8.46 | 87.22 | 4.32 |
| SVM INV none 128 | Lying | 0.00 | 0.00 | 0.00 | 20.30 | 7.64 | 72.07 |
| SVM561 | Walking | 99.60 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 |
| SVM561 | Upstairs | 2.55 | 97.45 | 0.00 | 0.00 | 0.00 | 0.00 |
| SVM561 | Downstairs | 0.48 | 0.71 | 98.57 | 0.24 | 0.00 | 0.00 |
| SVM561 | Sitting | 0.00 | 0.81 | 0.00 | 86.76 | 12.42 | 0.00 |
| SVM561 | Standing | 0.00 | 0.00 | 0.00 | 2.82 | 97.18 | 0.00 |
| SVM561 | Lying | 0.00 | 0.00 | 0.00 | 0.00 | 2.05 | 97.95 |

