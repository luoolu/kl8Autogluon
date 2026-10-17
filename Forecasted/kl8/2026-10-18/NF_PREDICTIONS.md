# KL8 NeuralForecast Predictions — 2026-10-18

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2097 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 05 | 13 | 16 | 21 | 24 | 25 | 26 | 28 | 34 | 36 | 40 | 50 | 53 | 59 | 61 | 74 | 79 | 80 |
| **PatchTST_MAE** | 02 | 07 | 15 | 27 | 30 | 31 | 35 | 38 | 39 | 40 | 44 | 45 | 48 | 50 | 51 | 54 | 60 | 65 | 68 | 73 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 40, 50
- **≥1/2 models**: (38 numbers) 01, 02, 04, 05, 07, 13, 15, 16, 21, 24, 25, 26, 27, 28, 30, 31, 34, 35, 36, 38, 39, 40, 44, 45, 48, 50, 51, 53, 54, 59, 60, 61, 65, 68, 73, 74, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
