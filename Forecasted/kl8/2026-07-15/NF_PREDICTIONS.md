# KL8 NeuralForecast Predictions — 2026-07-15

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2006 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 06 | 10 | 12 | 15 | 28 | 42 | 45 | 53 | 57 | 58 | 59 | 66 | 68 | 69 | 72 | 73 | 77 | 78 |
| **PatchTST_MAE** | 06 | 11 | 12 | 15 | 16 | 33 | 39 | 40 | 42 | 45 | 54 | 59 | 61 | 62 | 66 | 69 | 73 | 76 | 77 | 80 |


## Cross-model consensus

- **≥2/2 models**: (10 numbers) 06, 12, 15, 42, 45, 59, 66, 69, 73, 77
- **≥1/2 models**: (30 numbers) 01, 04, 06, 10, 11, 12, 15, 16, 28, 33, 39, 40, 42, 45, 53, 54, 57, 58, 59, 61, 62, 66, 68, 69, 72, 73, 76, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
