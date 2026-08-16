# KL8 NeuralForecast Predictions — 2026-08-17

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2039 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 08 | 11 | 14 | 18 | 19 | 21 | 22 | 24 | 25 | 29 | 41 | 43 | 61 | 69 | 71 | 72 | 76 | 78 | 80 |
| **PatchTST_MAE** | 07 | 10 | 11 | 12 | 14 | 15 | 18 | 19 | 21 | 22 | 24 | 29 | 32 | 37 | 43 | 45 | 49 | 51 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (12 numbers) 07, 11, 14, 18, 19, 21, 22, 24, 29, 43, 78, 80
- **≥1/2 models**: (28 numbers) 07, 08, 10, 11, 12, 14, 15, 18, 19, 21, 22, 24, 25, 29, 32, 37, 41, 43, 45, 49, 51, 61, 69, 71, 72, 76, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
