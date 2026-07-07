# KL8 NeuralForecast Predictions — 2026-07-08

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1999 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 11 | 16 | 20 | 21 | 29 | 32 | 33 | 36 | 39 | 52 | 53 | 54 | 59 | 62 | 67 | 75 | 77 | 79 | 80 |
| **PatchTST_MAE** | 02 | 05 | 09 | 16 | 19 | 20 | 26 | 27 | 30 | 33 | 35 | 39 | 44 | 46 | 47 | 54 | 56 | 61 | 72 | 77 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 16, 20, 33, 39, 54, 77
- **≥1/2 models**: (34 numbers) 02, 05, 07, 09, 11, 16, 19, 20, 21, 26, 27, 29, 30, 32, 33, 35, 36, 39, 44, 46, 47, 52, 53, 54, 56, 59, 61, 62, 67, 72, 75, 77, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
