# KL8 NeuralForecast Predictions — 2026-06-05

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1966 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 13 | 17 | 19 | 22 | 25 | 28 | 29 | 32 | 42 | 43 | 44 | 45 | 46 | 56 | 58 | 62 | 67 | 80 |
| **PatchTST_MAE** | 02 | 06 | 09 | 10 | 11 | 19 | 24 | 27 | 29 | 33 | 38 | 50 | 51 | 52 | 57 | 60 | 64 | 66 | 75 | 77 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 19, 29
- **≥1/2 models**: (38 numbers) 01, 02, 06, 08, 09, 10, 11, 13, 17, 19, 22, 24, 25, 27, 28, 29, 32, 33, 38, 42, 43, 44, 45, 46, 50, 51, 52, 56, 57, 58, 60, 62, 64, 66, 67, 75, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
