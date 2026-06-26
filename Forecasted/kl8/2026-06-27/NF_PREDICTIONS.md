# KL8 NeuralForecast Predictions — 2026-06-27

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1988 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 07 | 10 | 11 | 18 | 21 | 23 | 29 | 37 | 38 | 43 | 44 | 52 | 59 | 62 | 69 | 72 | 75 | 77 | 78 |
| **PatchTST_MAE** | 01 | 03 | 12 | 13 | 17 | 18 | 28 | 33 | 35 | 37 | 38 | 39 | 41 | 49 | 58 | 66 | 69 | 71 | 74 | 77 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 18, 37, 38, 69, 77
- **≥1/2 models**: (35 numbers) 01, 03, 06, 07, 10, 11, 12, 13, 17, 18, 21, 23, 28, 29, 33, 35, 37, 38, 39, 41, 43, 44, 49, 52, 58, 59, 62, 66, 69, 71, 72, 74, 75, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
