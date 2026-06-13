# KL8 NeuralForecast Predictions — 2026-06-14

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1975 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 04 | 07 | 12 | 25 | 37 | 38 | 43 | 44 | 45 | 55 | 58 | 59 | 62 | 70 | 74 | 77 | 78 | 79 |
| **PatchTST_MAE** | 02 | 04 | 07 | 10 | 12 | 13 | 14 | 17 | 18 | 23 | 24 | 33 | 38 | 41 | 47 | 50 | 54 | 62 | 75 | 77 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 04, 07, 12, 38, 62, 77
- **≥1/2 models**: (34 numbers) 01, 02, 03, 04, 07, 10, 12, 13, 14, 17, 18, 23, 24, 25, 33, 37, 38, 41, 43, 44, 45, 47, 50, 54, 55, 58, 59, 62, 70, 74, 75, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
