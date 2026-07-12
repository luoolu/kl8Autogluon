# KL8 NeuralForecast Predictions — 2026-07-13

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2004 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 06 | 10 | 12 | 19 | 28 | 29 | 36 | 42 | 49 | 53 | 56 | 59 | 64 | 68 | 69 | 72 | 73 | 77 | 78 |
| **PatchTST_MAE** | 01 | 09 | 10 | 11 | 15 | 16 | 21 | 22 | 25 | 27 | 30 | 33 | 42 | 54 | 61 | 62 | 68 | 73 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 01, 10, 42, 68, 73
- **≥1/2 models**: (35 numbers) 01, 06, 09, 10, 11, 12, 15, 16, 19, 21, 22, 25, 27, 28, 29, 30, 33, 36, 42, 49, 53, 54, 56, 59, 61, 62, 64, 68, 69, 72, 73, 76, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
