# KL8 NeuralForecast Predictions — 2026-11-02

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2112 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 05 | 16 | 19 | 24 | 25 | 26 | 28 | 33 | 34 | 40 | 47 | 50 | 58 | 68 | 73 | 75 | 79 |
| **PatchTST_MAE** | 03 | 09 | 13 | 16 | 25 | 26 | 27 | 34 | 40 | 41 | 43 | 56 | 58 | 61 | 66 | 67 | 71 | 72 | 75 | 78 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 03, 16, 25, 26, 34, 40, 58, 75
- **≥1/2 models**: (32 numbers) 02, 03, 04, 05, 09, 13, 16, 19, 24, 25, 26, 27, 28, 33, 34, 40, 41, 43, 47, 50, 56, 58, 61, 66, 67, 68, 71, 72, 73, 75, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
