# KL8 NeuralForecast Predictions — 2026-09-15

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2068 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 06 | 09 | 10 | 16 | 18 | 20 | 25 | 31 | 32 | 34 | 37 | 43 | 46 | 53 | 54 | 63 | 70 | 76 |
| **PatchTST_MAE** | 19 | 21 | 28 | 36 | 37 | 39 | 43 | 44 | 50 | 52 | 55 | 56 | 61 | 63 | 64 | 65 | 66 | 68 | 72 | 75 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 37, 43, 63
- **≥1/2 models**: (37 numbers) 01, 04, 06, 09, 10, 16, 18, 19, 20, 21, 25, 28, 31, 32, 34, 36, 37, 39, 43, 44, 46, 50, 52, 53, 54, 55, 56, 61, 63, 64, 65, 66, 68, 70, 72, 75, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
