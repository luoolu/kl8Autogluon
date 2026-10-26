# KL8 NeuralForecast Predictions — 2026-10-27

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2106 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 05 | 18 | 24 | 28 | 34 | 36 | 41 | 43 | 53 | 58 | 61 | 69 | 70 | 71 | 72 | 74 | 75 | 78 | 80 |
| **PatchTST_MAE** | 01 | 03 | 08 | 09 | 11 | 25 | 27 | 37 | 41 | 43 | 44 | 48 | 52 | 56 | 60 | 61 | 63 | 70 | 74 | 78 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 01, 41, 43, 61, 70, 74, 78
- **≥1/2 models**: (33 numbers) 01, 03, 05, 08, 09, 11, 18, 24, 25, 27, 28, 34, 36, 37, 41, 43, 44, 48, 52, 53, 56, 58, 60, 61, 63, 69, 70, 71, 72, 74, 75, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
