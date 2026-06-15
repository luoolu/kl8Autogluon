# KL8 NeuralForecast Predictions — 2026-06-16

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1977 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 04 | 06 | 08 | 14 | 15 | 23 | 28 | 40 | 50 | 51 | 52 | 53 | 60 | 61 | 64 | 74 | 75 | 77 | 79 |
| **PatchTST_MAE** | 02 | 03 | 07 | 10 | 11 | 12 | 17 | 18 | 19 | 24 | 27 | 38 | 39 | 54 | 59 | 62 | 66 | 70 | 73 | 77 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 02, 77
- **≥1/2 models**: (38 numbers) 02, 03, 04, 06, 07, 08, 10, 11, 12, 14, 15, 17, 18, 19, 23, 24, 27, 28, 38, 39, 40, 50, 51, 52, 53, 54, 59, 60, 61, 62, 64, 66, 70, 73, 74, 75, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
