# KL8 NeuralForecast Predictions — 2026-10-09

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2088 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 09 | 12 | 16 | 20 | 21 | 25 | 30 | 34 | 36 | 37 | 42 | 45 | 54 | 56 | 64 | 73 | 77 | 79 | 80 |
| **PatchTST_MAE** | 02 | 08 | 13 | 20 | 24 | 31 | 35 | 42 | 50 | 51 | 54 | 59 | 61 | 62 | 73 | 74 | 76 | 78 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 20, 42, 54, 73, 79, 80
- **≥1/2 models**: (34 numbers) 02, 07, 08, 09, 12, 13, 16, 20, 21, 24, 25, 30, 31, 34, 35, 36, 37, 42, 45, 50, 51, 54, 56, 59, 61, 62, 64, 73, 74, 76, 77, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
