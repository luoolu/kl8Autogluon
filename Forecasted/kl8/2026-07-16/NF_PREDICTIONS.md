# KL8 NeuralForecast Predictions — 2026-07-16

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2007 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 06 | 10 | 12 | 19 | 42 | 49 | 53 | 56 | 57 | 59 | 63 | 66 | 68 | 69 | 72 | 73 | 76 | 77 | 78 |
| **PatchTST_MAE** | 01 | 06 | 07 | 11 | 12 | 21 | 23 | 26 | 33 | 39 | 42 | 45 | 54 | 61 | 67 | 68 | 72 | 73 | 77 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 01, 06, 12, 42, 68, 72, 73, 77
- **≥1/2 models**: (32 numbers) 01, 06, 07, 10, 11, 12, 19, 21, 23, 26, 33, 39, 42, 45, 49, 53, 54, 56, 57, 59, 61, 63, 66, 67, 68, 69, 72, 73, 76, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
