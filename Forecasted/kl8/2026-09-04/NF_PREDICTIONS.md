# KL8 NeuralForecast Predictions — 2026-09-04

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2057 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 14 | 26 | 30 | 36 | 37 | 42 | 44 | 52 | 53 | 55 | 57 | 59 | 60 | 61 | 63 | 66 | 71 | 74 | 75 | 79 |
| **PatchTST_MAE** | 03 | 15 | 19 | 21 | 24 | 28 | 33 | 35 | 37 | 41 | 47 | 50 | 55 | 56 | 61 | 62 | 65 | 67 | 75 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 37, 55, 61, 75
- **≥1/2 models**: (36 numbers) 03, 14, 15, 19, 21, 24, 26, 28, 30, 33, 35, 36, 37, 41, 42, 44, 47, 50, 52, 53, 55, 56, 57, 59, 60, 61, 62, 63, 65, 66, 67, 71, 74, 75, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
