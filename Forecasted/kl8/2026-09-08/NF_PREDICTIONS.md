# KL8 NeuralForecast Predictions — 2026-09-08

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2061 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 07 | 10 | 23 | 25 | 28 | 33 | 34 | 35 | 38 | 40 | 41 | 42 | 46 | 49 | 57 | 59 | 67 | 71 |
| **PatchTST_MAE** | 06 | 16 | 17 | 21 | 28 | 32 | 33 | 37 | 38 | 44 | 47 | 51 | 55 | 61 | 63 | 64 | 68 | 75 | 78 | 79 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 28, 33, 38
- **≥1/2 models**: (37 numbers) 03, 05, 06, 07, 10, 16, 17, 21, 23, 25, 28, 32, 33, 34, 35, 37, 38, 40, 41, 42, 44, 46, 47, 49, 51, 55, 57, 59, 61, 63, 64, 67, 68, 71, 75, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
