# KL8 NeuralForecast Predictions — 2026-08-11

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2033 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 08 | 11 | 12 | 14 | 15 | 16 | 21 | 23 | 25 | 28 | 33 | 37 | 38 | 45 | 47 | 60 | 77 | 78 | 80 |
| **PatchTST_MAE** | 01 | 02 | 04 | 10 | 12 | 14 | 15 | 17 | 24 | 29 | 32 | 37 | 42 | 45 | 51 | 53 | 60 | 74 | 77 | 79 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 04, 12, 14, 15, 37, 45, 60, 77
- **≥1/2 models**: (32 numbers) 01, 02, 04, 08, 10, 11, 12, 14, 15, 16, 17, 21, 23, 24, 25, 28, 29, 32, 33, 37, 38, 42, 45, 47, 51, 53, 60, 74, 77, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
