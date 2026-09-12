# KL8 NeuralForecast Predictions — 2026-09-13

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2066 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 08 | 13 | 14 | 17 | 23 | 24 | 28 | 33 | 35 | 38 | 41 | 42 | 45 | 47 | 51 | 59 | 60 | 75 | 80 |
| **PatchTST_MAE** | 09 | 15 | 21 | 28 | 31 | 36 | 37 | 44 | 48 | 50 | 52 | 53 | 55 | 61 | 62 | 63 | 64 | 65 | 68 | 77 |


## Cross-model consensus

- **≥2/2 models**: (1 numbers) 28
- **≥1/2 models**: (39 numbers) 03, 08, 09, 13, 14, 15, 17, 21, 23, 24, 28, 31, 33, 35, 36, 37, 38, 41, 42, 44, 45, 47, 48, 50, 51, 52, 53, 55, 59, 60, 61, 62, 63, 64, 65, 68, 75, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
