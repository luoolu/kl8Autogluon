# KL8 NeuralForecast Predictions — 2026-06-06

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1967 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 13 | 16 | 17 | 19 | 22 | 25 | 28 | 29 | 32 | 42 | 43 | 46 | 49 | 57 | 58 | 59 | 62 | 67 |
| **PatchTST_MAE** | 02 | 04 | 06 | 07 | 10 | 11 | 14 | 18 | 19 | 27 | 33 | 38 | 39 | 40 | 50 | 57 | 60 | 66 | 70 | 77 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 19, 57
- **≥1/2 models**: (38 numbers) 01, 02, 04, 06, 07, 08, 10, 11, 13, 14, 16, 17, 18, 19, 22, 25, 27, 28, 29, 32, 33, 38, 39, 40, 42, 43, 46, 49, 50, 57, 58, 59, 60, 62, 66, 67, 70, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
