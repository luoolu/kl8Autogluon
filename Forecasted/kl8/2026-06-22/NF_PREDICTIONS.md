# KL8 NeuralForecast Predictions — 2026-06-22

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1983 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 04 | 07 | 10 | 17 | 21 | 24 | 31 | 34 | 40 | 41 | 48 | 50 | 52 | 54 | 59 | 67 | 68 | 74 | 75 |
| **PatchTST_MAE** | 01 | 02 | 11 | 12 | 13 | 17 | 18 | 23 | 37 | 38 | 39 | 44 | 49 | 56 | 63 | 69 | 71 | 76 | 77 | 78 |


## Cross-model consensus

- **≥2/2 models**: (1 numbers) 17
- **≥1/2 models**: (39 numbers) 01, 02, 03, 04, 07, 10, 11, 12, 13, 17, 18, 21, 23, 24, 31, 34, 37, 38, 39, 40, 41, 44, 48, 49, 50, 52, 54, 56, 59, 63, 67, 68, 69, 71, 74, 75, 76, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
