# KL8 NeuralForecast Predictions — 2026-07-26

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2017 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 07 | 18 | 19 | 24 | 29 | 31 | 32 | 37 | 40 | 46 | 47 | 48 | 51 | 52 | 54 | 66 | 74 | 75 | 78 |
| **PatchTST_MAE** | 06 | 10 | 12 | 15 | 18 | 23 | 27 | 29 | 32 | 39 | 40 | 42 | 44 | 46 | 53 | 61 | 62 | 67 | 69 | 73 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 18, 29, 32, 40, 46
- **≥1/2 models**: (35 numbers) 02, 06, 07, 10, 12, 15, 18, 19, 23, 24, 27, 29, 31, 32, 37, 39, 40, 42, 44, 46, 47, 48, 51, 52, 53, 54, 61, 62, 66, 67, 69, 73, 74, 75, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
