# KL8 NeuralForecast Predictions — 2026-10-20

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2099 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 11 | 18 | 27 | 32 | 37 | 38 | 39 | 40 | 43 | 48 | 51 | 55 | 58 | 63 | 64 | 65 | 67 | 68 | 70 | 76 |
| **PatchTST_MAE** | 01 | 06 | 07 | 09 | 15 | 16 | 22 | 31 | 35 | 39 | 41 | 44 | 45 | 48 | 49 | 54 | 56 | 60 | 72 | 73 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 39, 48
- **≥1/2 models**: (38 numbers) 01, 06, 07, 09, 11, 15, 16, 18, 22, 27, 31, 32, 35, 37, 38, 39, 40, 41, 43, 44, 45, 48, 49, 51, 54, 55, 56, 58, 60, 63, 64, 65, 67, 68, 70, 72, 73, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
