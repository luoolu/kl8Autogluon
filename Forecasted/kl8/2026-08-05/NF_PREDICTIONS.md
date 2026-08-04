# KL8 NeuralForecast Predictions — 2026-08-05

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2027 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 09 | 10 | 17 | 21 | 22 | 24 | 31 | 32 | 38 | 43 | 50 | 52 | 56 | 59 | 60 | 63 | 70 | 76 | 77 | 79 |
| **PatchTST_MAE** | 02 | 04 | 06 | 12 | 17 | 21 | 27 | 29 | 32 | 40 | 42 | 44 | 51 | 53 | 56 | 62 | 64 | 74 | 75 | 79 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 17, 21, 32, 56, 79
- **≥1/2 models**: (35 numbers) 02, 04, 06, 09, 10, 12, 17, 21, 22, 24, 27, 29, 31, 32, 38, 40, 42, 43, 44, 50, 51, 52, 53, 56, 59, 60, 62, 63, 64, 70, 74, 75, 76, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
