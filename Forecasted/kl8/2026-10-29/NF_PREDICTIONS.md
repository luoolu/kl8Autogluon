# KL8 NeuralForecast Predictions — 2026-10-29

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2108 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 15 | 20 | 21 | 26 | 34 | 35 | 38 | 40 | 42 | 43 | 45 | 46 | 48 | 49 | 54 | 57 | 59 | 60 | 65 |
| **PatchTST_MAE** | 01 | 07 | 09 | 11 | 15 | 16 | 25 | 27 | 30 | 41 | 43 | 44 | 55 | 56 | 58 | 66 | 67 | 70 | 72 | 75 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 15, 43
- **≥1/2 models**: (38 numbers) 01, 07, 08, 09, 11, 15, 16, 20, 21, 25, 26, 27, 30, 34, 35, 38, 40, 41, 42, 43, 44, 45, 46, 48, 49, 54, 55, 56, 57, 58, 59, 60, 65, 66, 67, 70, 72, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
