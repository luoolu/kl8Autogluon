# KL8 NeuralForecast Predictions — 2026-07-01

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1992 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 10 | 12 | 18 | 19 | 29 | 32 | 37 | 38 | 44 | 47 | 49 | 51 | 59 | 60 | 69 | 71 | 75 | 77 | 78 |
| **PatchTST_MAE** | 01 | 02 | 06 | 08 | 09 | 12 | 13 | 16 | 17 | 23 | 30 | 31 | 33 | 35 | 39 | 44 | 49 | 58 | 62 | 66 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 12, 44, 49
- **≥1/2 models**: (37 numbers) 01, 02, 06, 07, 08, 09, 10, 12, 13, 16, 17, 18, 19, 23, 29, 30, 31, 32, 33, 35, 37, 38, 39, 44, 47, 49, 51, 58, 59, 60, 62, 66, 69, 71, 75, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
