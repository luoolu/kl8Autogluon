# KL8 NeuralForecast Predictions — 2026-09-26

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2079 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 08 | 12 | 13 | 18 | 23 | 24 | 26 | 31 | 40 | 46 | 47 | 49 | 59 | 62 | 72 | 74 | 76 |
| **PatchTST_MAE** | 04 | 08 | 10 | 15 | 24 | 26 | 28 | 31 | 35 | 44 | 50 | 51 | 53 | 54 | 57 | 62 | 65 | 66 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 04, 08, 24, 26, 31, 62, 76
- **≥1/2 models**: (33 numbers) 01, 02, 04, 08, 10, 12, 13, 15, 18, 23, 24, 26, 28, 31, 35, 40, 44, 46, 47, 49, 50, 51, 53, 54, 57, 59, 62, 65, 66, 72, 74, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
