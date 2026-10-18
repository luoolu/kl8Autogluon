# KL8 NeuralForecast Predictions — 2026-10-19

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2098 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 11 | 18 | 22 | 27 | 32 | 37 | 38 | 39 | 41 | 43 | 48 | 51 | 55 | 63 | 64 | 65 | 67 | 68 | 70 | 76 |
| **PatchTST_MAE** | 09 | 11 | 16 | 17 | 30 | 32 | 35 | 37 | 39 | 44 | 45 | 48 | 49 | 52 | 54 | 55 | 60 | 66 | 67 | 73 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 11, 32, 37, 39, 48, 55, 67
- **≥1/2 models**: (33 numbers) 09, 11, 16, 17, 18, 22, 27, 30, 32, 35, 37, 38, 39, 41, 43, 44, 45, 48, 49, 51, 52, 54, 55, 60, 63, 64, 65, 66, 67, 68, 70, 73, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
