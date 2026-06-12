# KL8 NeuralForecast Predictions — 2026-05-21

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1951 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 05 | 08 | 11 | 17 | 28 | 34 | 38 | 41 | 43 | 47 | 49 | 51 | 59 | 60 | 63 | 66 | 73 | 76 | 78 |
| **PatchTST_MAE** | 02 | 10 | 12 | 26 | 31 | 33 | 38 | 39 | 41 | 43 | 45 | 52 | 54 | 57 | 61 | 63 | 66 | 67 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 38, 41, 43, 63, 66, 76, 78
- **≥1/2 models**: (33 numbers) 02, 04, 05, 08, 10, 11, 12, 17, 26, 28, 31, 33, 34, 38, 39, 41, 43, 45, 47, 49, 51, 52, 54, 57, 59, 60, 61, 63, 66, 67, 73, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
