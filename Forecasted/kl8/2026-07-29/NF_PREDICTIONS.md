# KL8 NeuralForecast Predictions — 2026-07-29

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2020 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 14 | 17 | 19 | 24 | 26 | 27 | 29 | 37 | 39 | 40 | 44 | 46 | 47 | 51 | 54 | 56 | 64 | 70 | 74 | 75 |
| **PatchTST_MAE** | 04 | 06 | 12 | 14 | 18 | 23 | 27 | 29 | 30 | 32 | 42 | 44 | 46 | 48 | 53 | 55 | 59 | 62 | 73 | 75 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 14, 27, 29, 44, 46, 75
- **≥1/2 models**: (34 numbers) 04, 06, 12, 14, 17, 18, 19, 23, 24, 26, 27, 29, 30, 32, 37, 39, 40, 42, 44, 46, 47, 48, 51, 53, 54, 55, 56, 59, 62, 64, 70, 73, 74, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
