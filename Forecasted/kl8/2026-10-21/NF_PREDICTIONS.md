# KL8 NeuralForecast Predictions — 2026-10-21

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2100 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 11 | 15 | 17 | 18 | 22 | 27 | 32 | 37 | 38 | 39 | 47 | 48 | 49 | 51 | 65 | 67 | 70 | 71 | 76 |
| **PatchTST_MAE** | 01 | 08 | 09 | 11 | 15 | 23 | 27 | 30 | 31 | 38 | 40 | 44 | 45 | 48 | 51 | 52 | 60 | 63 | 70 | 73 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 01, 11, 15, 27, 38, 48, 51, 70
- **≥1/2 models**: (32 numbers) 01, 08, 09, 11, 15, 17, 18, 22, 23, 27, 30, 31, 32, 37, 38, 39, 40, 44, 45, 47, 48, 49, 51, 52, 60, 63, 65, 67, 70, 71, 73, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
