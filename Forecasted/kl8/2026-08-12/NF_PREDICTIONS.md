# KL8 NeuralForecast Predictions — 2026-08-12

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2034 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 08 | 12 | 14 | 15 | 16 | 23 | 25 | 28 | 32 | 40 | 45 | 47 | 70 | 72 | 74 | 76 | 77 | 78 | 80 |
| **PatchTST_MAE** | 02 | 04 | 08 | 10 | 12 | 17 | 18 | 21 | 29 | 32 | 37 | 42 | 44 | 45 | 47 | 51 | 53 | 58 | 59 | 60 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 04, 08, 12, 32, 45, 47
- **≥1/2 models**: (34 numbers) 02, 04, 08, 10, 12, 14, 15, 16, 17, 18, 21, 23, 25, 28, 29, 32, 37, 40, 42, 44, 45, 47, 51, 53, 58, 59, 60, 70, 72, 74, 76, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
