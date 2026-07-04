# KL8 NeuralForecast Predictions — 2026-07-05

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1996 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 10 | 12 | 14 | 17 | 28 | 29 | 35 | 40 | 42 | 49 | 50 | 56 | 57 | 58 | 65 | 69 | 71 | 72 | 73 | 76 |
| **PatchTST_MAE** | 01 | 02 | 08 | 09 | 16 | 21 | 27 | 30 | 31 | 33 | 39 | 44 | 61 | 63 | 66 | 67 | 69 | 76 | 77 | 80 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 69, 76
- **≥1/2 models**: (38 numbers) 01, 02, 08, 09, 10, 12, 14, 16, 17, 21, 27, 28, 29, 30, 31, 33, 35, 39, 40, 42, 44, 49, 50, 56, 57, 58, 61, 63, 65, 66, 67, 69, 71, 72, 73, 76, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
