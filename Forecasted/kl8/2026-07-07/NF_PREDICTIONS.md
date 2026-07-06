# KL8 NeuralForecast Predictions — 2026-07-07

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1998 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 06 | 10 | 12 | 14 | 28 | 35 | 41 | 42 | 49 | 50 | 56 | 57 | 58 | 60 | 65 | 69 | 71 | 74 |
| **PatchTST_MAE** | 02 | 08 | 09 | 11 | 15 | 16 | 20 | 25 | 27 | 30 | 31 | 33 | 35 | 39 | 54 | 55 | 61 | 62 | 76 | 79 |


## Cross-model consensus

- **≥2/2 models**: (1 numbers) 35
- **≥1/2 models**: (39 numbers) 01, 02, 04, 06, 08, 09, 10, 11, 12, 14, 15, 16, 20, 25, 27, 28, 30, 31, 33, 35, 39, 41, 42, 49, 50, 54, 55, 56, 57, 58, 60, 61, 62, 65, 69, 71, 74, 76, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
