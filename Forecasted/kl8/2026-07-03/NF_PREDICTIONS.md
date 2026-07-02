# KL8 NeuralForecast Predictions — 2026-07-03

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1994 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 16 | 20 | 21 | 24 | 25 | 31 | 33 | 36 | 40 | 41 | 43 | 44 | 48 | 52 | 55 | 61 | 68 | 75 | 79 |
| **PatchTST_MAE** | 01 | 02 | 03 | 08 | 09 | 12 | 17 | 24 | 27 | 30 | 33 | 35 | 39 | 47 | 56 | 58 | 61 | 73 | 74 | 76 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 24, 33, 61
- **≥1/2 models**: (37 numbers) 01, 02, 03, 06, 08, 09, 12, 16, 17, 20, 21, 24, 25, 27, 30, 31, 33, 35, 36, 39, 40, 41, 43, 44, 47, 48, 52, 55, 56, 58, 61, 68, 73, 74, 75, 76, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
