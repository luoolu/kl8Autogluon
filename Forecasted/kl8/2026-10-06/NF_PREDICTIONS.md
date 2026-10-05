# KL8 NeuralForecast Predictions — 2026-10-06

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2085 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 13 | 14 | 17 | 18 | 19 | 30 | 32 | 33 | 35 | 40 | 44 | 45 | 56 | 61 | 72 | 74 | 75 | 76 |
| **PatchTST_MAE** | 02 | 08 | 15 | 21 | 23 | 24 | 30 | 31 | 35 | 37 | 42 | 47 | 50 | 54 | 60 | 62 | 66 | 73 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 02, 30, 35
- **≥1/2 models**: (37 numbers) 01, 02, 08, 13, 14, 15, 17, 18, 19, 21, 23, 24, 30, 31, 32, 33, 35, 37, 40, 42, 44, 45, 47, 50, 54, 56, 60, 61, 62, 66, 72, 73, 74, 75, 76, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
