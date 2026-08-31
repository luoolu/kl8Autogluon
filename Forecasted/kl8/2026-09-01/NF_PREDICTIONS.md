# KL8 NeuralForecast Predictions — 2026-09-01

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2054 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 08 | 14 | 16 | 20 | 26 | 28 | 46 | 47 | 48 | 52 | 55 | 56 | 59 | 61 | 64 | 74 | 77 | 78 | 80 |
| **PatchTST_MAE** | 03 | 07 | 17 | 19 | 20 | 21 | 24 | 25 | 28 | 33 | 34 | 35 | 36 | 41 | 42 | 44 | 47 | 55 | 61 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 20, 28, 47, 55, 61, 78
- **≥1/2 models**: (34 numbers) 03, 04, 07, 08, 14, 16, 17, 19, 20, 21, 24, 25, 26, 28, 33, 34, 35, 36, 41, 42, 44, 46, 47, 48, 52, 55, 56, 59, 61, 64, 74, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
