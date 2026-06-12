# KL8 NeuralForecast Predictions — 2026-05-27

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1957 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 08 | 13 | 18 | 19 | 20 | 21 | 25 | 27 | 28 | 29 | 32 | 42 | 51 | 55 | 57 | 59 | 64 | 73 | 79 |
| **PatchTST_MAE** | 02 | 06 | 09 | 11 | 33 | 38 | 39 | 42 | 43 | 45 | 49 | 51 | 52 | 57 | 60 | 64 | 66 | 75 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 06, 42, 51, 57, 64
- **≥1/2 models**: (35 numbers) 02, 06, 08, 09, 11, 13, 18, 19, 20, 21, 25, 27, 28, 29, 32, 33, 38, 39, 42, 43, 45, 49, 51, 52, 55, 57, 59, 60, 64, 66, 73, 75, 76, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
