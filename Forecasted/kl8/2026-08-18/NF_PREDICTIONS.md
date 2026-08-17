# KL8 NeuralForecast Predictions — 2026-08-18

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2040 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 08 | 11 | 12 | 14 | 18 | 19 | 21 | 22 | 24 | 25 | 41 | 43 | 61 | 69 | 71 | 72 | 76 | 78 | 80 |
| **PatchTST_MAE** | 02 | 04 | 07 | 12 | 13 | 14 | 20 | 21 | 24 | 35 | 37 | 45 | 47 | 51 | 58 | 60 | 67 | 71 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 07, 12, 14, 21, 24, 71, 78, 80
- **≥1/2 models**: (32 numbers) 02, 04, 07, 08, 11, 12, 13, 14, 18, 19, 20, 21, 22, 24, 25, 35, 37, 41, 43, 45, 47, 51, 58, 60, 61, 67, 69, 71, 72, 76, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
