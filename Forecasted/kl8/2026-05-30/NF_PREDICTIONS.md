# KL8 NeuralForecast Predictions — 2026-05-30

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1960 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 06 | 07 | 10 | 14 | 15 | 20 | 23 | 26 | 30 | 41 | 43 | 47 | 53 | 54 | 61 | 63 | 69 | 78 |
| **PatchTST_MAE** | 06 | 09 | 11 | 14 | 19 | 23 | 26 | 28 | 30 | 33 | 36 | 38 | 43 | 47 | 51 | 53 | 57 | 60 | 63 | 76 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 06, 14, 23, 26, 30, 43, 47, 53, 63
- **≥1/2 models**: (31 numbers) 02, 03, 06, 07, 09, 10, 11, 14, 15, 19, 20, 23, 26, 28, 30, 33, 36, 38, 41, 43, 47, 51, 53, 54, 57, 60, 61, 63, 69, 76, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
