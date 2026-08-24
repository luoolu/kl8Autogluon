# KL8 NeuralForecast Predictions — 2026-08-25

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2047 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 19 | 20 | 22 | 25 | 27 | 28 | 34 | 35 | 36 | 38 | 40 | 41 | 54 | 57 | 67 | 68 | 75 | 79 |
| **PatchTST_MAE** | 03 | 05 | 07 | 10 | 15 | 18 | 20 | 21 | 24 | 25 | 28 | 33 | 35 | 36 | 41 | 43 | 45 | 46 | 51 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 03, 05, 20, 25, 28, 35, 36, 41
- **≥1/2 models**: (32 numbers) 03, 05, 07, 10, 15, 18, 19, 20, 21, 22, 24, 25, 27, 28, 33, 34, 35, 36, 38, 40, 41, 43, 45, 46, 51, 54, 57, 67, 68, 75, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
