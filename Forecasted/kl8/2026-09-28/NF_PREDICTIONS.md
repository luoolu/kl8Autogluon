# KL8 NeuralForecast Predictions — 2026-09-28

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2081 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 07 | 12 | 13 | 14 | 17 | 24 | 26 | 30 | 33 | 44 | 45 | 47 | 50 | 54 | 60 | 61 | 74 | 79 | 80 |
| **PatchTST_MAE** | 02 | 04 | 07 | 08 | 30 | 31 | 35 | 50 | 51 | 52 | 53 | 55 | 56 | 60 | 62 | 65 | 66 | 73 | 74 | 76 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 02, 07, 30, 50, 60, 74
- **≥1/2 models**: (34 numbers) 02, 04, 07, 08, 12, 13, 14, 17, 24, 26, 30, 31, 33, 35, 44, 45, 47, 50, 51, 52, 53, 54, 55, 56, 60, 61, 62, 65, 66, 73, 74, 76, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
