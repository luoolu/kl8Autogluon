# KL8 NeuralForecast Predictions — 2026-06-24

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1985 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 08 | 09 | 13 | 14 | 15 | 28 | 35 | 39 | 40 | 51 | 56 | 57 | 58 | 60 | 69 | 71 | 73 | 76 | 80 |
| **PatchTST_MAE** | 01 | 07 | 12 | 13 | 17 | 18 | 19 | 30 | 37 | 38 | 44 | 49 | 54 | 56 | 58 | 59 | 63 | 69 | 71 | 77 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 13, 56, 58, 69, 71
- **≥1/2 models**: (35 numbers) 01, 02, 07, 08, 09, 12, 13, 14, 15, 17, 18, 19, 28, 30, 35, 37, 38, 39, 40, 44, 49, 51, 54, 56, 57, 58, 59, 60, 63, 69, 71, 73, 76, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
