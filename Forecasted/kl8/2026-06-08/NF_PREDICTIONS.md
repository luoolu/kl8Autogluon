# KL8 NeuralForecast Predictions — 2026-06-08

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1969 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 07 | 10 | 14 | 15 | 24 | 27 | 34 | 35 | 38 | 45 | 50 | 52 | 54 | 69 | 70 | 74 | 77 |
| **PatchTST_MAE** | 02 | 07 | 09 | 10 | 11 | 14 | 18 | 26 | 28 | 30 | 38 | 39 | 41 | 50 | 53 | 54 | 60 | 62 | 66 | 77 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 02, 07, 10, 14, 38, 50, 54, 77
- **≥1/2 models**: (32 numbers) 02, 03, 04, 07, 09, 10, 11, 14, 15, 18, 24, 26, 27, 28, 30, 34, 35, 38, 39, 41, 45, 50, 52, 53, 54, 60, 62, 66, 69, 70, 74, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
