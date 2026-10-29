# KL8 NeuralForecast Predictions — 2026-10-30

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2109 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 07 | 08 | 09 | 11 | 13 | 18 | 29 | 34 | 36 | 41 | 43 | 44 | 69 | 71 | 72 | 74 | 78 | 80 |
| **PatchTST_MAE** | 01 | 05 | 09 | 11 | 14 | 22 | 23 | 27 | 30 | 39 | 40 | 41 | 43 | 44 | 47 | 61 | 66 | 70 | 72 | 75 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 01, 09, 11, 41, 43, 44, 72
- **≥1/2 models**: (33 numbers) 01, 03, 05, 07, 08, 09, 11, 13, 14, 18, 22, 23, 27, 29, 30, 34, 36, 39, 40, 41, 43, 44, 47, 61, 66, 69, 70, 71, 72, 74, 75, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
