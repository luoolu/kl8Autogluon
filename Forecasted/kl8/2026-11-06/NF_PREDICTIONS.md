# KL8 NeuralForecast Predictions — 2026-11-06

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2116 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 09 | 11 | 15 | 27 | 30 | 31 | 32 | 37 | 38 | 41 | 48 | 49 | 55 | 65 | 66 | 67 | 70 | 72 |
| **PatchTST_MAE** | 05 | 07 | 09 | 11 | 16 | 18 | 25 | 34 | 36 | 43 | 44 | 47 | 50 | 52 | 56 | 58 | 61 | 66 | 68 | 75 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 09, 11, 66
- **≥1/2 models**: (37 numbers) 01, 05, 07, 08, 09, 11, 15, 16, 18, 25, 27, 30, 31, 32, 34, 36, 37, 38, 41, 43, 44, 47, 48, 49, 50, 52, 55, 56, 58, 61, 65, 66, 67, 68, 70, 72, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
