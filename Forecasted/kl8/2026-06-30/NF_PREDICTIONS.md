# KL8 NeuralForecast Predictions — 2026-06-30

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1991 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 09 | 16 | 21 | 24 | 25 | 30 | 31 | 33 | 34 | 40 | 46 | 48 | 55 | 61 | 66 | 67 | 74 | 76 |
| **PatchTST_MAE** | 01 | 02 | 03 | 09 | 17 | 21 | 24 | 25 | 30 | 33 | 35 | 39 | 41 | 49 | 56 | 57 | 69 | 71 | 73 | 76 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 02, 09, 21, 24, 25, 30, 33, 76
- **≥1/2 models**: (32 numbers) 01, 02, 03, 06, 09, 16, 17, 21, 24, 25, 30, 31, 33, 34, 35, 39, 40, 41, 46, 48, 49, 55, 56, 57, 61, 66, 67, 69, 71, 73, 74, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
