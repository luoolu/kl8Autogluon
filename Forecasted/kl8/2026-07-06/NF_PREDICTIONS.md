# KL8 NeuralForecast Predictions — 2026-07-06

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1997 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 05 | 06 | 17 | 20 | 28 | 35 | 37 | 41 | 42 | 43 | 49 | 50 | 51 | 56 | 58 | 66 | 69 | 71 | 75 |
| **PatchTST_MAE** | 02 | 05 | 07 | 08 | 09 | 16 | 21 | 24 | 25 | 26 | 31 | 33 | 39 | 44 | 51 | 55 | 57 | 61 | 73 | 76 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 05, 51
- **≥1/2 models**: (38 numbers) 01, 02, 05, 06, 07, 08, 09, 16, 17, 20, 21, 24, 25, 26, 28, 31, 33, 35, 37, 39, 41, 42, 43, 44, 49, 50, 51, 55, 56, 57, 58, 61, 66, 69, 71, 73, 75, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
