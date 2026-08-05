# KL8 NeuralForecast Predictions — 2026-08-06

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2028 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 12 | 14 | 15 | 17 | 22 | 23 | 24 | 26 | 29 | 30 | 34 | 38 | 40 | 42 | 45 | 67 | 69 | 70 | 74 | 75 |
| **PatchTST_MAE** | 02 | 04 | 10 | 17 | 19 | 24 | 27 | 28 | 29 | 32 | 39 | 40 | 42 | 44 | 46 | 51 | 53 | 64 | 67 | 71 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 17, 24, 29, 40, 42, 67
- **≥1/2 models**: (34 numbers) 02, 04, 10, 12, 14, 15, 17, 19, 22, 23, 24, 26, 27, 28, 29, 30, 32, 34, 38, 39, 40, 42, 44, 45, 46, 51, 53, 64, 67, 69, 70, 71, 74, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
