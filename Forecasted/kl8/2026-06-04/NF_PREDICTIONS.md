# KL8 NeuralForecast Predictions — 2026-06-04

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1965 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 25 | 27 | 29 | 32 | 34 | 38 | 39 | 41 | 42 | 43 | 45 | 46 | 58 | 61 | 67 | 72 | 76 | 78 |
| **PatchTST_MAE** | 04 | 06 | 11 | 12 | 14 | 19 | 27 | 30 | 39 | 50 | 51 | 53 | 57 | 60 | 63 | 65 | 72 | 75 | 76 | 77 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 27, 39, 72, 76
- **≥1/2 models**: (36 numbers) 03, 04, 05, 06, 11, 12, 14, 19, 25, 27, 29, 30, 32, 34, 38, 39, 41, 42, 43, 45, 46, 50, 51, 53, 57, 58, 60, 61, 63, 65, 67, 72, 75, 76, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
