# KL8 NeuralForecast Predictions — 2026-11-04

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2114 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 19 | 21 | 25 | 26 | 28 | 34 | 40 | 42 | 43 | 45 | 50 | 54 | 57 | 62 | 64 | 75 | 77 |
| **PatchTST_MAE** | 05 | 09 | 16 | 17 | 25 | 27 | 34 | 39 | 43 | 44 | 53 | 56 | 58 | 61 | 66 | 68 | 73 | 74 | 75 | 78 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 25, 34, 43, 75
- **≥1/2 models**: (36 numbers) 02, 03, 04, 05, 09, 16, 17, 19, 21, 25, 26, 27, 28, 34, 39, 40, 42, 43, 44, 45, 50, 53, 54, 56, 57, 58, 61, 62, 64, 66, 68, 73, 74, 75, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
