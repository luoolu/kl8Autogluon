# KL8 NeuralForecast Predictions — 2026-06-26

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1987 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 10 | 12 | 17 | 21 | 24 | 38 | 43 | 44 | 45 | 52 | 54 | 59 | 62 | 68 | 72 | 75 | 77 | 78 | 79 |
| **PatchTST_MAE** | 02 | 08 | 11 | 12 | 17 | 18 | 27 | 30 | 37 | 38 | 39 | 41 | 49 | 58 | 69 | 70 | 71 | 73 | 76 | 77 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 12, 17, 38, 77
- **≥1/2 models**: (36 numbers) 02, 07, 08, 10, 11, 12, 17, 18, 21, 24, 27, 30, 37, 38, 39, 41, 43, 44, 45, 49, 52, 54, 58, 59, 62, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
