# KL8 NeuralForecast Predictions — 2026-11-01

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2111 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 05 | 09 | 16 | 18 | 19 | 25 | 28 | 34 | 47 | 50 | 56 | 58 | 61 | 68 | 69 | 73 | 75 | 79 |
| **PatchTST_MAE** | 01 | 05 | 09 | 11 | 17 | 19 | 22 | 27 | 30 | 40 | 41 | 43 | 44 | 52 | 56 | 58 | 63 | 69 | 71 | 72 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 05, 09, 19, 56, 58, 69
- **≥1/2 models**: (34 numbers) 01, 02, 03, 05, 09, 11, 16, 17, 18, 19, 22, 25, 27, 28, 30, 34, 40, 41, 43, 44, 47, 50, 52, 56, 58, 61, 63, 68, 69, 71, 72, 73, 75, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
