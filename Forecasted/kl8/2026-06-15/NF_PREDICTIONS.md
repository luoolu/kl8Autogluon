# KL8 NeuralForecast Predictions — 2026-06-15

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1976 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 04 | 06 | 08 | 09 | 14 | 15 | 28 | 39 | 40 | 48 | 52 | 60 | 61 | 69 | 74 | 75 | 76 | 77 | 79 |
| **PatchTST_MAE** | 03 | 04 | 07 | 10 | 11 | 12 | 14 | 17 | 18 | 24 | 27 | 30 | 38 | 41 | 50 | 54 | 59 | 64 | 72 | 77 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 04, 14, 77
- **≥1/2 models**: (37 numbers) 02, 03, 04, 06, 07, 08, 09, 10, 11, 12, 14, 15, 17, 18, 24, 27, 28, 30, 38, 39, 40, 41, 48, 50, 52, 54, 59, 60, 61, 64, 69, 72, 74, 75, 76, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
