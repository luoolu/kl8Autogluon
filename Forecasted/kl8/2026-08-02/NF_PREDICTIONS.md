# KL8 NeuralForecast Predictions — 2026-08-02

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2024 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 04 | 17 | 19 | 20 | 24 | 26 | 29 | 31 | 32 | 40 | 44 | 47 | 50 | 52 | 56 | 60 | 64 | 76 | 79 |
| **PatchTST_MAE** | 02 | 04 | 07 | 12 | 17 | 18 | 24 | 27 | 29 | 32 | 37 | 40 | 42 | 44 | 46 | 51 | 53 | 67 | 74 | 75 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 02, 04, 17, 24, 29, 32, 40, 44
- **≥1/2 models**: (32 numbers) 02, 04, 07, 12, 17, 18, 19, 20, 24, 26, 27, 29, 31, 32, 37, 40, 42, 44, 46, 47, 50, 51, 52, 53, 56, 60, 64, 67, 74, 75, 76, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
