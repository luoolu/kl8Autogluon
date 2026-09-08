# KL8 NeuralForecast Predictions — 2026-09-09

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2062 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 11 | 16 | 17 | 20 | 21 | 27 | 30 | 32 | 37 | 39 | 55 | 62 | 63 | 64 | 68 | 70 | 72 | 75 |
| **PatchTST_MAE** | 03 | 17 | 19 | 21 | 28 | 32 | 36 | 37 | 44 | 51 | 52 | 53 | 55 | 60 | 61 | 62 | 68 | 69 | 73 | 75 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 17, 21, 32, 37, 55, 62, 68, 75
- **≥1/2 models**: (32 numbers) 02, 03, 06, 11, 16, 17, 19, 20, 21, 27, 28, 30, 32, 36, 37, 39, 44, 51, 52, 53, 55, 60, 61, 62, 63, 64, 68, 69, 70, 72, 73, 75


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
