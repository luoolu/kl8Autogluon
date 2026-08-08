# KL8 NeuralForecast Predictions — 2026-08-09

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2031 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 05 | 06 | 19 | 26 | 29 | 30 | 39 | 40 | 42 | 44 | 46 | 54 | 55 | 61 | 62 | 66 | 68 | 69 | 71 | 75 |
| **PatchTST_MAE** | 02 | 04 | 10 | 12 | 14 | 15 | 17 | 21 | 24 | 27 | 29 | 32 | 42 | 44 | 45 | 47 | 51 | 56 | 60 | 75 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 29, 42, 44, 75
- **≥1/2 models**: (36 numbers) 02, 04, 05, 06, 10, 12, 14, 15, 17, 19, 21, 24, 26, 27, 29, 30, 32, 39, 40, 42, 44, 45, 46, 47, 51, 54, 55, 56, 60, 61, 62, 66, 68, 69, 71, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
