# KL8 NeuralForecast Predictions — 2026-06-28

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1989 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 09 | 14 | 16 | 25 | 30 | 31 | 34 | 35 | 39 | 40 | 46 | 48 | 50 | 61 | 67 | 69 | 74 | 76 | 80 |
| **PatchTST_MAE** | 01 | 02 | 08 | 12 | 13 | 17 | 24 | 33 | 38 | 44 | 49 | 55 | 56 | 58 | 61 | 66 | 69 | 71 | 76 | 77 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 01, 61, 69, 76
- **≥1/2 models**: (36 numbers) 01, 02, 08, 09, 12, 13, 14, 16, 17, 24, 25, 30, 31, 33, 34, 35, 38, 39, 40, 44, 46, 48, 49, 50, 55, 56, 58, 61, 66, 67, 69, 71, 74, 76, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
