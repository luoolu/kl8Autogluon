# KL8 NeuralForecast Predictions — 2026-06-12

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1973 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 08 | 09 | 11 | 12 | 14 | 17 | 20 | 27 | 28 | 34 | 38 | 43 | 50 | 51 | 62 | 69 | 77 | 78 | 79 |
| **PatchTST_MAE** | 02 | 04 | 07 | 10 | 11 | 14 | 18 | 24 | 30 | 35 | 38 | 45 | 50 | 53 | 59 | 60 | 66 | 72 | 75 | 77 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 07, 11, 14, 38, 50, 77
- **≥1/2 models**: (34 numbers) 02, 04, 07, 08, 09, 10, 11, 12, 14, 17, 18, 20, 24, 27, 28, 30, 34, 35, 38, 43, 45, 50, 51, 53, 59, 60, 62, 66, 69, 72, 75, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
