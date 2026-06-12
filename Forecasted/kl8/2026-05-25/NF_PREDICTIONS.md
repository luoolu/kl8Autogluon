# KL8 NeuralForecast Predictions — 2026-05-25

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1955 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 05 | 14 | 15 | 23 | 24 | 35 | 39 | 44 | 45 | 47 | 48 | 52 | 54 | 61 | 69 | 75 | 77 | 80 |
| **PatchTST_MAE** | 09 | 12 | 19 | 26 | 31 | 32 | 33 | 34 | 38 | 39 | 43 | 51 | 57 | 60 | 61 | 66 | 71 | 75 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 39, 61, 75
- **≥1/2 models**: (37 numbers) 02, 03, 05, 09, 12, 14, 15, 19, 23, 24, 26, 31, 32, 33, 34, 35, 38, 39, 43, 44, 45, 47, 48, 51, 52, 54, 57, 60, 61, 66, 69, 71, 75, 76, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
