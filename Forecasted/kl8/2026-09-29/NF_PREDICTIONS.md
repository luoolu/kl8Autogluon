# KL8 NeuralForecast Predictions — 2026-09-29

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2082 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 07 | 12 | 13 | 14 | 24 | 26 | 30 | 33 | 44 | 45 | 47 | 50 | 54 | 60 | 61 | 64 | 74 | 79 |
| **PatchTST_MAE** | 01 | 02 | 04 | 08 | 23 | 28 | 31 | 35 | 46 | 50 | 53 | 54 | 61 | 62 | 65 | 72 | 73 | 76 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 02, 50, 54, 61
- **≥1/2 models**: (36 numbers) 01, 02, 04, 06, 07, 08, 12, 13, 14, 23, 24, 26, 28, 30, 31, 33, 35, 44, 45, 46, 47, 50, 53, 54, 60, 61, 62, 64, 65, 72, 73, 74, 76, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
