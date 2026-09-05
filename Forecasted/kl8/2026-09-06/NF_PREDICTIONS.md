# KL8 NeuralForecast Predictions — 2026-09-06

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2059 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 11 | 14 | 30 | 31 | 37 | 50 | 52 | 53 | 55 | 56 | 60 | 61 | 62 | 63 | 64 | 66 | 68 | 70 | 72 | 75 |
| **PatchTST_MAE** | 03 | 17 | 21 | 28 | 35 | 36 | 41 | 42 | 44 | 47 | 48 | 51 | 52 | 55 | 61 | 62 | 64 | 68 | 75 | 79 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 52, 55, 61, 62, 64, 68, 75
- **≥1/2 models**: (33 numbers) 03, 11, 14, 17, 21, 28, 30, 31, 35, 36, 37, 41, 42, 44, 47, 48, 50, 51, 52, 53, 55, 56, 60, 61, 62, 63, 64, 66, 68, 70, 72, 75, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
