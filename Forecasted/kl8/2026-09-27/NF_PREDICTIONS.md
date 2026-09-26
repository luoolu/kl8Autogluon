# KL8 NeuralForecast Predictions — 2026-09-27

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2080 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 08 | 11 | 12 | 13 | 14 | 23 | 24 | 40 | 46 | 47 | 49 | 57 | 59 | 60 | 62 | 72 | 74 |
| **PatchTST_MAE** | 02 | 04 | 08 | 13 | 23 | 26 | 29 | 31 | 34 | 50 | 51 | 52 | 53 | 54 | 62 | 65 | 66 | 73 | 74 | 76 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 02, 04, 08, 13, 23, 62, 74
- **≥1/2 models**: (33 numbers) 01, 02, 04, 08, 11, 12, 13, 14, 23, 24, 26, 29, 31, 34, 40, 46, 47, 49, 50, 51, 52, 53, 54, 57, 59, 60, 62, 65, 66, 72, 73, 74, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
