# KL8 NeuralForecast Predictions — 2026-05-23

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1953 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 08 | 10 | 17 | 28 | 33 | 34 | 38 | 41 | 43 | 47 | 49 | 51 | 59 | 60 | 62 | 64 | 73 | 76 |
| **PatchTST_MAE** | 08 | 09 | 11 | 12 | 16 | 18 | 19 | 32 | 33 | 38 | 39 | 43 | 56 | 57 | 60 | 61 | 63 | 66 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 08, 33, 38, 43, 60, 76
- **≥1/2 models**: (34 numbers) 01, 04, 08, 09, 10, 11, 12, 16, 17, 18, 19, 28, 32, 33, 34, 38, 39, 41, 43, 47, 49, 51, 56, 57, 59, 60, 61, 62, 63, 64, 66, 73, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
