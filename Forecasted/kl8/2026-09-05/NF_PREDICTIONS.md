# KL8 NeuralForecast Predictions — 2026-09-05

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2058 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 14 | 26 | 31 | 36 | 37 | 42 | 44 | 50 | 52 | 53 | 55 | 60 | 61 | 62 | 63 | 64 | 66 | 70 | 72 | 75 |
| **PatchTST_MAE** | 02 | 03 | 09 | 15 | 17 | 18 | 21 | 24 | 28 | 35 | 37 | 42 | 47 | 48 | 51 | 53 | 55 | 61 | 68 | 74 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 37, 42, 53, 55, 61
- **≥1/2 models**: (35 numbers) 02, 03, 09, 14, 15, 17, 18, 21, 24, 26, 28, 31, 35, 36, 37, 42, 44, 47, 48, 50, 51, 52, 53, 55, 60, 61, 62, 63, 64, 66, 68, 70, 72, 74, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
