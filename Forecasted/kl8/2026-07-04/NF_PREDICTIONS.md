# KL8 NeuralForecast Predictions — 2026-07-04

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1995 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 11 | 16 | 19 | 20 | 21 | 23 | 24 | 25 | 31 | 33 | 43 | 44 | 51 | 52 | 53 | 55 | 61 | 67 | 75 |
| **PatchTST_MAE** | 02 | 08 | 09 | 11 | 13 | 17 | 24 | 25 | 30 | 31 | 33 | 35 | 39 | 48 | 54 | 55 | 61 | 69 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 11, 24, 25, 31, 33, 55, 61
- **≥1/2 models**: (33 numbers) 02, 06, 08, 09, 11, 13, 16, 17, 19, 20, 21, 23, 24, 25, 30, 31, 33, 35, 39, 43, 44, 48, 51, 52, 53, 54, 55, 61, 67, 69, 75, 76, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
