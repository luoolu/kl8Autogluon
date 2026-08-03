# KL8 NeuralForecast Predictions — 2026-08-04

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2026 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 14 | 17 | 18 | 23 | 26 | 27 | 29 | 30 | 34 | 40 | 44 | 45 | 50 | 55 | 62 | 64 | 69 | 75 | 76 |
| **PatchTST_MAE** | 02 | 04 | 10 | 12 | 17 | 19 | 27 | 29 | 31 | 32 | 42 | 44 | 46 | 47 | 51 | 53 | 59 | 67 | 70 | 75 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 17, 27, 29, 44, 75
- **≥1/2 models**: (35 numbers) 02, 04, 06, 10, 12, 14, 17, 18, 19, 23, 26, 27, 29, 30, 31, 32, 34, 40, 42, 44, 45, 46, 47, 50, 51, 53, 55, 59, 62, 64, 67, 69, 70, 75, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
