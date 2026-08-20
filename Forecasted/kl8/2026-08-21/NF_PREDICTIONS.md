# KL8 NeuralForecast Predictions — 2026-08-21

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2043 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 05 | 06 | 17 | 18 | 20 | 21 | 24 | 25 | 34 | 35 | 39 | 41 | 43 | 48 | 49 | 58 | 67 | 80 |
| **PatchTST_MAE** | 02 | 05 | 07 | 10 | 12 | 17 | 18 | 21 | 24 | 25 | 28 | 33 | 35 | 37 | 38 | 51 | 58 | 60 | 61 | 80 |


## Cross-model consensus

- **≥2/2 models**: (10 numbers) 02, 05, 17, 18, 21, 24, 25, 35, 58, 80
- **≥1/2 models**: (30 numbers) 02, 03, 05, 06, 07, 10, 12, 17, 18, 20, 21, 24, 25, 28, 33, 34, 35, 37, 38, 39, 41, 43, 48, 49, 51, 58, 60, 61, 67, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
