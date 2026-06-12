# KL8 NeuralForecast Predictions — 2026-06-01

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1962 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 05 | 06 | 10 | 11 | 14 | 23 | 32 | 34 | 38 | 41 | 43 | 46 | 47 | 53 | 54 | 58 | 61 | 69 | 78 |
| **PatchTST_MAE** | 06 | 08 | 09 | 10 | 11 | 19 | 23 | 28 | 33 | 38 | 39 | 49 | 51 | 57 | 60 | 63 | 64 | 66 | 76 | 77 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 06, 10, 11, 23, 38
- **≥1/2 models**: (35 numbers) 02, 05, 06, 08, 09, 10, 11, 14, 19, 23, 28, 32, 33, 34, 38, 39, 41, 43, 46, 47, 49, 51, 53, 54, 57, 58, 60, 61, 63, 64, 66, 69, 76, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
