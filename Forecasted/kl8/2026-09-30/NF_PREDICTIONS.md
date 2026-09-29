# KL8 NeuralForecast Predictions — 2026-09-30

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2083 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 07 | 08 | 13 | 14 | 18 | 19 | 24 | 30 | 32 | 40 | 41 | 45 | 47 | 50 | 51 | 60 | 62 | 74 | 76 |
| **PatchTST_MAE** | 01 | 02 | 04 | 08 | 29 | 31 | 33 | 42 | 49 | 50 | 51 | 54 | 55 | 61 | 62 | 65 | 72 | 73 | 74 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 02, 08, 50, 51, 62, 74
- **≥1/2 models**: (34 numbers) 01, 02, 04, 07, 08, 13, 14, 18, 19, 24, 29, 30, 31, 32, 33, 40, 41, 42, 45, 47, 49, 50, 51, 54, 55, 60, 61, 62, 65, 72, 73, 74, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
