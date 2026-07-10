# KL8 NeuralForecast Predictions — 2026-07-11

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2002 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 10 | 12 | 15 | 19 | 27 | 29 | 32 | 36 | 38 | 49 | 53 | 54 | 56 | 59 | 64 | 72 | 73 | 77 | 79 | 80 |
| **PatchTST_MAE** | 08 | 09 | 10 | 12 | 16 | 20 | 22 | 30 | 33 | 35 | 38 | 39 | 42 | 54 | 59 | 61 | 63 | 64 | 73 | 79 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 10, 12, 38, 54, 59, 64, 73, 79
- **≥1/2 models**: (32 numbers) 08, 09, 10, 12, 15, 16, 19, 20, 22, 27, 29, 30, 32, 33, 35, 36, 38, 39, 42, 49, 53, 54, 56, 59, 61, 63, 64, 72, 73, 77, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
