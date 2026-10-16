# KL8 NeuralForecast Predictions — 2026-10-17

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2096 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 09 | 10 | 14 | 27 | 38 | 39 | 40 | 41 | 43 | 48 | 49 | 51 | 58 | 63 | 64 | 65 | 68 | 70 | 76 |
| **PatchTST_MAE** | 09 | 11 | 31 | 35 | 39 | 44 | 45 | 48 | 50 | 51 | 54 | 55 | 56 | 60 | 63 | 64 | 65 | 68 | 73 | 78 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 09, 39, 48, 51, 63, 64, 65, 68
- **≥1/2 models**: (32 numbers) 03, 09, 10, 11, 14, 27, 31, 35, 38, 39, 40, 41, 43, 44, 45, 48, 49, 50, 51, 54, 55, 56, 58, 60, 63, 64, 65, 68, 70, 73, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
