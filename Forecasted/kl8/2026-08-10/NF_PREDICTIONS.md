# KL8 NeuralForecast Predictions — 2026-08-10

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2032 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 08 | 10 | 11 | 14 | 16 | 21 | 23 | 25 | 28 | 33 | 38 | 43 | 45 | 47 | 60 | 65 | 76 | 77 | 80 |
| **PatchTST_MAE** | 02 | 04 | 10 | 12 | 14 | 17 | 19 | 23 | 24 | 29 | 32 | 35 | 37 | 40 | 42 | 51 | 53 | 60 | 75 | 78 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 04, 10, 14, 23, 60
- **≥1/2 models**: (35 numbers) 02, 04, 08, 10, 11, 12, 14, 16, 17, 19, 21, 23, 24, 25, 28, 29, 32, 33, 35, 37, 38, 40, 42, 43, 45, 47, 51, 53, 60, 65, 75, 76, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
