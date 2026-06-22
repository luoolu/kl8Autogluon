# KL8 NeuralForecast Predictions — 2026-06-23

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1984 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 04 | 07 | 10 | 12 | 17 | 21 | 24 | 27 | 31 | 34 | 38 | 52 | 59 | 67 | 68 | 72 | 75 | 77 | 79 |
| **PatchTST_MAE** | 07 | 11 | 12 | 14 | 17 | 18 | 22 | 27 | 28 | 35 | 37 | 38 | 49 | 50 | 58 | 66 | 69 | 71 | 74 | 77 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 07, 12, 17, 27, 38, 77
- **≥1/2 models**: (34 numbers) 03, 04, 07, 10, 11, 12, 14, 17, 18, 21, 22, 24, 27, 28, 31, 34, 35, 37, 38, 49, 50, 52, 58, 59, 66, 67, 68, 69, 71, 72, 74, 75, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
