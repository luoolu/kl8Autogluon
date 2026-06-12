# KL8 NeuralForecast Predictions — 2026-05-24

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1954 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 05 | 08 | 10 | 17 | 23 | 25 | 28 | 32 | 33 | 34 | 38 | 39 | 41 | 43 | 47 | 49 | 51 | 64 | 79 |
| **PatchTST_MAE** | 01 | 09 | 12 | 19 | 26 | 36 | 38 | 39 | 43 | 55 | 58 | 60 | 61 | 62 | 63 | 66 | 73 | 76 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 38, 39, 43
- **≥1/2 models**: (37 numbers) 01, 04, 05, 08, 09, 10, 12, 17, 19, 23, 25, 26, 28, 32, 33, 34, 36, 38, 39, 41, 43, 47, 49, 51, 55, 58, 60, 61, 62, 63, 64, 66, 73, 76, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
