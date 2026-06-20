# KL8 NeuralForecast Predictions — 2026-06-21

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1982 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 04 | 07 | 10 | 14 | 21 | 24 | 30 | 33 | 34 | 40 | 48 | 50 | 52 | 53 | 59 | 67 | 72 | 74 | 75 |
| **PatchTST_MAE** | 02 | 03 | 07 | 12 | 17 | 18 | 23 | 27 | 35 | 37 | 38 | 39 | 44 | 49 | 50 | 59 | 60 | 69 | 77 | 78 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 03, 07, 50, 59
- **≥1/2 models**: (36 numbers) 02, 03, 04, 07, 10, 12, 14, 17, 18, 21, 23, 24, 27, 30, 33, 34, 35, 37, 38, 39, 40, 44, 48, 49, 50, 52, 53, 59, 60, 67, 69, 72, 74, 75, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
