# KL8 NeuralForecast Predictions — 2026-07-27

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2018 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 14 | 19 | 24 | 29 | 31 | 32 | 36 | 37 | 39 | 40 | 46 | 47 | 51 | 64 | 66 | 70 | 74 | 75 | 78 |
| **PatchTST_MAE** | 01 | 02 | 06 | 11 | 12 | 13 | 15 | 19 | 27 | 42 | 44 | 45 | 53 | 64 | 69 | 71 | 72 | 73 | 75 | 78 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 19, 64, 75, 78
- **≥1/2 models**: (36 numbers) 01, 02, 06, 07, 11, 12, 13, 14, 15, 19, 24, 27, 29, 31, 32, 36, 37, 39, 40, 42, 44, 45, 46, 47, 51, 53, 64, 66, 69, 70, 71, 72, 73, 74, 75, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
