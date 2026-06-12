# KL8 NeuralForecast Predictions — 2026-06-13

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1974 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 04 | 07 | 12 | 17 | 25 | 37 | 38 | 43 | 44 | 45 | 58 | 59 | 62 | 68 | 70 | 77 | 78 | 79 |
| **PatchTST_MAE** | 02 | 04 | 07 | 10 | 12 | 17 | 21 | 23 | 24 | 37 | 38 | 44 | 50 | 51 | 53 | 60 | 66 | 75 | 77 | 78 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 04, 07, 12, 17, 37, 38, 44, 77, 78
- **≥1/2 models**: (31 numbers) 01, 02, 03, 04, 07, 10, 12, 17, 21, 23, 24, 25, 37, 38, 43, 44, 45, 50, 51, 53, 58, 59, 60, 62, 66, 68, 70, 75, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
