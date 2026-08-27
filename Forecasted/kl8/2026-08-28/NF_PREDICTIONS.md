# KL8 NeuralForecast Predictions — 2026-08-28

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2050 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 05 | 07 | 11 | 12 | 14 | 18 | 21 | 24 | 25 | 29 | 37 | 51 | 58 | 60 | 70 | 71 | 74 | 75 |
| **PatchTST_MAE** | 03 | 05 | 07 | 18 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 35 | 41 | 47 | 48 | 51 | 61 | 64 | 65 | 80 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 05, 07, 18, 21, 24, 25, 51
- **≥1/2 models**: (33 numbers) 01, 02, 03, 05, 07, 11, 12, 14, 18, 20, 21, 22, 24, 25, 28, 29, 33, 35, 37, 41, 47, 48, 51, 58, 60, 61, 64, 65, 70, 71, 74, 75, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
