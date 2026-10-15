# KL8 NeuralForecast Predictions — 2026-10-16

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2095 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 05 | 13 | 21 | 26 | 28 | 32 | 33 | 34 | 36 | 42 | 50 | 61 | 69 | 73 | 74 | 79 | 80 |
| **PatchTST_MAE** | 02 | 07 | 09 | 15 | 16 | 23 | 31 | 35 | 43 | 44 | 45 | 47 | 48 | 50 | 51 | 54 | 60 | 63 | 64 | 73 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 02, 50, 73
- **≥1/2 models**: (37 numbers) 01, 02, 04, 05, 07, 09, 13, 15, 16, 21, 23, 26, 28, 31, 32, 33, 34, 35, 36, 42, 43, 44, 45, 47, 48, 50, 51, 54, 60, 61, 63, 64, 69, 73, 74, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
