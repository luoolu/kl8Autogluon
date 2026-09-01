# KL8 NeuralForecast Predictions — 2026-09-02

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2055 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 14 | 17 | 26 | 28 | 30 | 31 | 42 | 44 | 52 | 53 | 54 | 55 | 56 | 59 | 61 | 63 | 64 | 66 | 74 | 77 |
| **PatchTST_MAE** | 03 | 15 | 20 | 24 | 28 | 34 | 35 | 36 | 41 | 42 | 44 | 46 | 47 | 51 | 55 | 56 | 61 | 68 | 75 | 79 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 28, 42, 44, 55, 56, 61
- **≥1/2 models**: (34 numbers) 03, 14, 15, 17, 20, 24, 26, 28, 30, 31, 34, 35, 36, 41, 42, 44, 46, 47, 51, 52, 53, 54, 55, 56, 59, 61, 63, 64, 66, 68, 74, 75, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
