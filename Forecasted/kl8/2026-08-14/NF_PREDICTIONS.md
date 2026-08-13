# KL8 NeuralForecast Predictions — 2026-08-14

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2036 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 08 | 12 | 14 | 15 | 16 | 21 | 23 | 25 | 37 | 45 | 58 | 60 | 61 | 66 | 71 | 72 | 74 | 77 | 80 |
| **PatchTST_MAE** | 04 | 10 | 12 | 14 | 17 | 19 | 21 | 27 | 32 | 36 | 37 | 42 | 44 | 45 | 51 | 53 | 60 | 71 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 12, 14, 21, 37, 45, 60, 71, 80
- **≥1/2 models**: (32 numbers) 04, 07, 08, 10, 12, 14, 15, 16, 17, 19, 21, 23, 25, 27, 32, 36, 37, 42, 44, 45, 51, 53, 58, 60, 61, 66, 71, 72, 74, 76, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
