# KL8 NeuralForecast Predictions — 2026-08-29

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2051 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 05 | 11 | 12 | 14 | 21 | 24 | 25 | 29 | 37 | 51 | 58 | 60 | 70 | 71 | 72 | 74 | 78 | 80 |
| **PatchTST_MAE** | 03 | 05 | 07 | 08 | 13 | 18 | 20 | 21 | 24 | 25 | 28 | 33 | 35 | 36 | 38 | 41 | 47 | 48 | 51 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 05, 21, 24, 25, 51, 78
- **≥1/2 models**: (34 numbers) 01, 02, 03, 05, 07, 08, 11, 12, 13, 14, 18, 20, 21, 24, 25, 28, 29, 33, 35, 36, 37, 38, 41, 47, 48, 51, 58, 60, 70, 71, 72, 74, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
