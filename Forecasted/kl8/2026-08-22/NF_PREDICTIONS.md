# KL8 NeuralForecast Predictions — 2026-08-22

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2044 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 05 | 06 | 17 | 18 | 20 | 24 | 25 | 29 | 34 | 35 | 39 | 41 | 43 | 48 | 49 | 58 | 67 | 80 |
| **PatchTST_MAE** | 03 | 12 | 14 | 18 | 19 | 20 | 21 | 24 | 28 | 33 | 34 | 35 | 36 | 47 | 51 | 57 | 60 | 71 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 03, 18, 20, 24, 34, 35, 80
- **≥1/2 models**: (33 numbers) 02, 03, 05, 06, 12, 14, 17, 18, 19, 20, 21, 24, 25, 28, 29, 33, 34, 35, 36, 39, 41, 43, 47, 48, 49, 51, 57, 58, 60, 67, 71, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
