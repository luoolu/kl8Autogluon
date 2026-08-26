# KL8 NeuralForecast Predictions — 2026-08-27

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2049 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 04 | 09 | 16 | 20 | 30 | 34 | 36 | 42 | 44 | 46 | 47 | 48 | 50 | 53 | 54 | 64 | 65 | 68 | 73 |
| **PatchTST_MAE** | 03 | 05 | 08 | 10 | 15 | 17 | 18 | 19 | 20 | 21 | 24 | 28 | 35 | 41 | 45 | 46 | 47 | 51 | 67 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 03, 20, 46, 47
- **≥1/2 models**: (36 numbers) 03, 04, 05, 08, 09, 10, 15, 16, 17, 18, 19, 20, 21, 24, 28, 30, 34, 35, 36, 41, 42, 44, 45, 46, 47, 48, 50, 51, 53, 54, 64, 65, 67, 68, 73, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
