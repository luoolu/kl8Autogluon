# KL8 NeuralForecast Predictions — 2026-10-13

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2092 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 06 | 07 | 09 | 16 | 25 | 27 | 35 | 39 | 41 | 42 | 44 | 45 | 48 | 59 | 60 | 64 | 68 | 73 | 77 |
| **PatchTST_MAE** | 02 | 07 | 09 | 13 | 17 | 20 | 30 | 31 | 35 | 37 | 44 | 45 | 50 | 52 | 54 | 56 | 59 | 60 | 63 | 73 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 07, 09, 35, 44, 45, 59, 60, 73
- **≥1/2 models**: (32 numbers) 02, 03, 06, 07, 09, 13, 16, 17, 20, 25, 27, 30, 31, 35, 37, 39, 41, 42, 44, 45, 48, 50, 52, 54, 56, 59, 60, 63, 64, 68, 73, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
