# KL8 NeuralForecast Predictions — 2026-08-23

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2045 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 05 | 17 | 18 | 25 | 28 | 33 | 34 | 35 | 38 | 39 | 40 | 41 | 54 | 57 | 58 | 67 | 68 | 79 |
| **PatchTST_MAE** | 02 | 03 | 05 | 12 | 14 | 15 | 19 | 20 | 21 | 22 | 23 | 24 | 35 | 36 | 41 | 45 | 51 | 55 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 02, 03, 05, 35, 41
- **≥1/2 models**: (35 numbers) 02, 03, 05, 12, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 28, 33, 34, 35, 36, 38, 39, 40, 41, 45, 51, 54, 55, 57, 58, 67, 68, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
