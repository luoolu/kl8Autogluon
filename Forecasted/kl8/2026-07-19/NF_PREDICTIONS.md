# KL8 NeuralForecast Predictions — 2026-07-19

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2010 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 10 | 11 | 12 | 15 | 18 | 25 | 28 | 34 | 42 | 45 | 57 | 58 | 65 | 66 | 67 | 69 | 75 | 78 |
| **PatchTST_MAE** | 01 | 05 | 10 | 11 | 12 | 14 | 27 | 30 | 32 | 33 | 42 | 49 | 55 | 57 | 59 | 69 | 72 | 73 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 01, 10, 11, 12, 42, 57, 69, 78
- **≥1/2 models**: (32 numbers) 01, 04, 05, 10, 11, 12, 14, 15, 18, 25, 27, 28, 30, 32, 33, 34, 42, 45, 49, 55, 57, 58, 59, 65, 66, 67, 69, 72, 73, 75, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
