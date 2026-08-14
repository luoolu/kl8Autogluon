# KL8 NeuralForecast Predictions — 2026-08-15

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2037 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 09 | 12 | 19 | 21 | 22 | 29 | 36 | 37 | 40 | 42 | 44 | 55 | 61 | 62 | 68 | 69 | 71 | 76 | 80 |
| **PatchTST_MAE** | 02 | 10 | 12 | 14 | 16 | 19 | 21 | 24 | 25 | 29 | 32 | 37 | 42 | 45 | 51 | 60 | 62 | 74 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 12, 19, 21, 29, 37, 42, 62, 76, 80
- **≥1/2 models**: (31 numbers) 02, 08, 09, 10, 12, 14, 16, 19, 21, 22, 24, 25, 29, 32, 36, 37, 40, 42, 44, 45, 51, 55, 60, 61, 62, 68, 69, 71, 74, 76, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
