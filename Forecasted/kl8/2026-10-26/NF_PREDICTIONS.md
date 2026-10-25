# KL8 NeuralForecast Predictions — 2026-10-26

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2105 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 05 | 08 | 11 | 13 | 17 | 26 | 28 | 34 | 43 | 53 | 58 | 61 | 69 | 70 | 71 | 72 | 74 | 75 | 80 |
| **PatchTST_MAE** | 06 | 07 | 09 | 11 | 15 | 22 | 27 | 29 | 31 | 36 | 38 | 39 | 41 | 43 | 44 | 48 | 51 | 52 | 72 | 78 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 11, 43, 72
- **≥1/2 models**: (37 numbers) 01, 05, 06, 07, 08, 09, 11, 13, 15, 17, 22, 26, 27, 28, 29, 31, 34, 36, 38, 39, 41, 43, 44, 48, 51, 52, 53, 58, 61, 69, 70, 71, 72, 74, 75, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
