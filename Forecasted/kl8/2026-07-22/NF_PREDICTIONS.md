# KL8 NeuralForecast Predictions — 2026-07-22

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2013 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 06 | 11 | 18 | 23 | 25 | 29 | 34 | 38 | 41 | 42 | 44 | 45 | 57 | 58 | 65 | 66 | 67 | 71 | 78 |
| **PatchTST_MAE** | 01 | 06 | 10 | 11 | 12 | 15 | 18 | 23 | 28 | 30 | 32 | 33 | 45 | 46 | 49 | 59 | 67 | 69 | 73 | 80 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 06, 11, 18, 23, 45, 67
- **≥1/2 models**: (34 numbers) 01, 03, 06, 10, 11, 12, 15, 18, 23, 25, 28, 29, 30, 32, 33, 34, 38, 41, 42, 44, 45, 46, 49, 57, 58, 59, 65, 66, 67, 69, 71, 73, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
