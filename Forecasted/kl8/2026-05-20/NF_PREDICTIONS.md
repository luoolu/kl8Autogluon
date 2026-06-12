# KL8 NeuralForecast Predictions — 2026-05-20

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1950 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 14 | 15 | 16 | 28 | 34 | 35 | 41 | 43 | 47 | 50 | 51 | 52 | 54 | 60 | 63 | 73 | 74 | 78 |
| **PatchTST_MAE** | 03 | 09 | 12 | 17 | 33 | 36 | 38 | 39 | 43 | 45 | 54 | 57 | 58 | 61 | 62 | 63 | 66 | 75 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 43, 54, 63, 78
- **≥1/2 models**: (36 numbers) 01, 03, 04, 09, 12, 14, 15, 16, 17, 28, 33, 34, 35, 36, 38, 39, 41, 43, 45, 47, 50, 51, 52, 54, 57, 58, 60, 61, 62, 63, 66, 73, 74, 75, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
