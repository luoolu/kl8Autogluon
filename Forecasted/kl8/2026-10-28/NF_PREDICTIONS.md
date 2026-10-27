# KL8 NeuralForecast Predictions — 2026-10-28

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2107 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 05 | 09 | 13 | 18 | 25 | 28 | 29 | 34 | 36 | 41 | 43 | 53 | 58 | 61 | 69 | 71 | 74 | 75 | 78 | 80 |
| **PatchTST_MAE** | 01 | 05 | 09 | 11 | 17 | 22 | 27 | 30 | 37 | 41 | 43 | 44 | 51 | 52 | 58 | 68 | 69 | 72 | 75 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 05, 09, 41, 43, 58, 69, 75, 80
- **≥1/2 models**: (32 numbers) 01, 05, 09, 11, 13, 17, 18, 22, 25, 27, 28, 29, 30, 34, 36, 37, 41, 43, 44, 51, 52, 53, 58, 61, 68, 69, 71, 72, 74, 75, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
