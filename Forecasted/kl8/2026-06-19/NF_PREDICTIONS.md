# KL8 NeuralForecast Predictions — 2026-06-19

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1980 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 04 | 09 | 10 | 14 | 21 | 24 | 30 | 36 | 40 | 41 | 48 | 50 | 52 | 53 | 60 | 67 | 72 | 74 | 75 |
| **PatchTST_MAE** | 04 | 07 | 10 | 11 | 12 | 17 | 18 | 23 | 37 | 38 | 39 | 47 | 54 | 58 | 59 | 60 | 66 | 70 | 71 | 77 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 04, 10, 60
- **≥1/2 models**: (37 numbers) 02, 04, 07, 09, 10, 11, 12, 14, 17, 18, 21, 23, 24, 30, 36, 37, 38, 39, 40, 41, 47, 48, 50, 52, 53, 54, 58, 59, 60, 66, 67, 70, 71, 72, 74, 75, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
