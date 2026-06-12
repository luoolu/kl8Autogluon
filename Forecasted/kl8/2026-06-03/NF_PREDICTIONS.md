# KL8 NeuralForecast Predictions — 2026-06-03

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1964 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 05 | 06 | 08 | 10 | 17 | 19 | 20 | 22 | 24 | 25 | 27 | 32 | 42 | 43 | 46 | 48 | 54 | 56 | 58 | 62 |
| **PatchTST_MAE** | 08 | 09 | 11 | 14 | 23 | 31 | 33 | 38 | 39 | 40 | 47 | 51 | 52 | 53 | 57 | 60 | 63 | 66 | 72 | 77 |


## Cross-model consensus

- **≥2/2 models**: (1 numbers) 08
- **≥1/2 models**: (39 numbers) 05, 06, 08, 09, 10, 11, 14, 17, 19, 20, 22, 23, 24, 25, 27, 31, 32, 33, 38, 39, 40, 42, 43, 46, 47, 48, 51, 52, 53, 54, 56, 57, 58, 60, 62, 63, 66, 72, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
