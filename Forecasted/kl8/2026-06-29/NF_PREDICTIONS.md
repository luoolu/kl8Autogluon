# KL8 NeuralForecast Predictions — 2026-06-29

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1990 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 09 | 14 | 16 | 24 | 25 | 28 | 31 | 33 | 34 | 40 | 46 | 48 | 55 | 61 | 66 | 67 | 74 | 76 |
| **PatchTST_MAE** | 04 | 05 | 09 | 12 | 18 | 26 | 27 | 33 | 35 | 37 | 39 | 40 | 42 | 49 | 56 | 58 | 60 | 61 | 69 | 73 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 09, 33, 40, 61
- **≥1/2 models**: (36 numbers) 01, 04, 05, 08, 09, 12, 14, 16, 18, 24, 25, 26, 27, 28, 31, 33, 34, 35, 37, 39, 40, 42, 46, 48, 49, 55, 56, 58, 60, 61, 66, 67, 69, 73, 74, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
