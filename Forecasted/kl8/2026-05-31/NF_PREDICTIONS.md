# KL8 NeuralForecast Predictions — 2026-05-31

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1961 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 21 | 32 | 34 | 38 | 41 | 43 | 45 | 46 | 52 | 54 | 58 | 61 | 63 | 68 | 74 | 76 | 78 | 80 |
| **PatchTST_MAE** | 08 | 09 | 11 | 12 | 16 | 18 | 19 | 23 | 31 | 32 | 33 | 38 | 39 | 51 | 57 | 60 | 61 | 63 | 64 | 71 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 32, 38, 61, 63
- **≥1/2 models**: (36 numbers) 03, 05, 08, 09, 11, 12, 16, 18, 19, 21, 23, 31, 32, 33, 34, 38, 39, 41, 43, 45, 46, 51, 52, 54, 57, 58, 60, 61, 63, 64, 68, 71, 74, 76, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
