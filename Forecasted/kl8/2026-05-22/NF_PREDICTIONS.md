# KL8 NeuralForecast Predictions — 2026-05-22

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1952 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 05 | 08 | 11 | 14 | 17 | 28 | 34 | 43 | 47 | 49 | 51 | 57 | 59 | 60 | 63 | 66 | 76 | 78 |
| **PatchTST_MAE** | 07 | 19 | 25 | 28 | 31 | 32 | 33 | 36 | 38 | 39 | 43 | 44 | 45 | 47 | 50 | 52 | 61 | 66 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 28, 43, 47, 66, 76, 78
- **≥1/2 models**: (34 numbers) 01, 04, 05, 07, 08, 11, 14, 17, 19, 25, 28, 31, 32, 33, 34, 36, 38, 39, 43, 44, 45, 47, 49, 50, 51, 52, 57, 59, 60, 61, 63, 66, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
