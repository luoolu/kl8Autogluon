# KL8 NeuralForecast Predictions — 2026-08-30

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2052 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 09 | 15 | 16 | 27 | 28 | 33 | 38 | 46 | 47 | 48 | 52 | 53 | 56 | 59 | 64 | 65 | 66 | 67 | 73 |
| **PatchTST_MAE** | 03 | 07 | 12 | 18 | 21 | 24 | 26 | 28 | 33 | 34 | 35 | 41 | 44 | 47 | 51 | 59 | 60 | 61 | 68 | 79 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 28, 33, 47, 59
- **≥1/2 models**: (36 numbers) 03, 04, 07, 09, 12, 15, 16, 18, 21, 24, 26, 27, 28, 33, 34, 35, 38, 41, 44, 46, 47, 48, 51, 52, 53, 56, 59, 60, 61, 64, 65, 66, 67, 68, 73, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
