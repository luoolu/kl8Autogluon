# KL8 NeuralForecast Predictions — 2026-08-16

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2038 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 16 | 17 | 26 | 31 | 32 | 38 | 39 | 50 | 52 | 53 | 54 | 56 | 59 | 64 | 65 | 67 | 73 | 75 | 79 |
| **PatchTST_MAE** | 08 | 10 | 12 | 14 | 18 | 20 | 21 | 24 | 28 | 32 | 37 | 41 | 45 | 46 | 47 | 51 | 60 | 76 | 77 | 78 |


## Cross-model consensus

- **≥2/2 models**: (1 numbers) 32
- **≥1/2 models**: (39 numbers) 04, 08, 10, 12, 14, 16, 17, 18, 20, 21, 24, 26, 28, 31, 32, 37, 38, 39, 41, 45, 46, 47, 50, 51, 52, 53, 54, 56, 59, 60, 64, 65, 67, 73, 75, 76, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
