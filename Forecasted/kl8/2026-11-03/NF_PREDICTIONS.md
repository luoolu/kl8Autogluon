# KL8 NeuralForecast Predictions — 2026-11-03

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2113 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 05 | 10 | 16 | 21 | 24 | 25 | 26 | 28 | 33 | 40 | 42 | 50 | 58 | 59 | 64 | 68 | 75 |
| **PatchTST_MAE** | 02 | 05 | 09 | 11 | 22 | 25 | 27 | 34 | 36 | 43 | 47 | 51 | 52 | 58 | 61 | 68 | 71 | 72 | 75 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 02, 05, 25, 58, 68, 75
- **≥1/2 models**: (34 numbers) 02, 03, 04, 05, 09, 10, 11, 16, 21, 22, 24, 25, 26, 27, 28, 33, 34, 36, 40, 42, 43, 47, 50, 51, 52, 58, 59, 61, 64, 68, 71, 72, 75, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
