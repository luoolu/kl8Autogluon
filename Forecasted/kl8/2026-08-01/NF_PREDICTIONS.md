# KL8 NeuralForecast Predictions — 2026-08-01

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2023 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 17 | 19 | 20 | 24 | 26 | 29 | 31 | 32 | 40 | 44 | 45 | 47 | 50 | 56 | 59 | 60 | 64 | 76 | 79 |
| **PatchTST_MAE** | 02 | 04 | 06 | 07 | 10 | 12 | 15 | 17 | 29 | 32 | 37 | 40 | 42 | 44 | 45 | 46 | 49 | 62 | 73 | 75 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 04, 17, 29, 32, 40, 44, 45
- **≥1/2 models**: (33 numbers) 02, 04, 06, 07, 10, 12, 15, 17, 19, 20, 24, 26, 29, 31, 32, 37, 40, 42, 44, 45, 46, 47, 49, 50, 56, 59, 60, 62, 64, 73, 75, 76, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
