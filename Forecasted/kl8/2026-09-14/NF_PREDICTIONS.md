# KL8 NeuralForecast Predictions — 2026-09-14

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2067 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 06 | 07 | 09 | 31 | 32 | 34 | 37 | 39 | 43 | 46 | 53 | 55 | 63 | 68 | 70 | 71 | 76 |
| **PatchTST_MAE** | 08 | 09 | 10 | 21 | 28 | 29 | 31 | 37 | 44 | 51 | 53 | 55 | 56 | 63 | 64 | 68 | 70 | 75 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 09, 31, 37, 53, 55, 63, 68, 70
- **≥1/2 models**: (32 numbers) 01, 02, 04, 06, 07, 08, 09, 10, 21, 28, 29, 31, 32, 34, 37, 39, 43, 44, 46, 51, 53, 55, 56, 63, 64, 68, 70, 71, 75, 76, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
