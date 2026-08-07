# KL8 NeuralForecast Predictions — 2026-08-08

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2030 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 06 | 17 | 22 | 24 | 26 | 27 | 29 | 30 | 40 | 42 | 44 | 46 | 54 | 61 | 69 | 72 | 74 | 75 |
| **PatchTST_MAE** | 02 | 04 | 10 | 14 | 16 | 17 | 18 | 29 | 32 | 37 | 40 | 42 | 44 | 45 | 46 | 51 | 53 | 59 | 67 | 75 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 17, 29, 40, 42, 44, 46, 75
- **≥1/2 models**: (33 numbers) 02, 03, 04, 05, 06, 10, 14, 16, 17, 18, 22, 24, 26, 27, 29, 30, 32, 37, 40, 42, 44, 45, 46, 51, 53, 54, 59, 61, 67, 69, 72, 74, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
