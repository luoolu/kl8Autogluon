# KL8 NeuralForecast Predictions — 2026-06-02

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1963 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 10 | 11 | 14 | 20 | 22 | 23 | 24 | 35 | 40 | 42 | 47 | 48 | 53 | 54 | 64 | 69 | 77 | 79 |
| **PatchTST_MAE** | 06 | 08 | 09 | 10 | 11 | 14 | 18 | 19 | 33 | 35 | 39 | 40 | 47 | 50 | 51 | 53 | 57 | 60 | 65 | 75 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 06, 10, 11, 14, 35, 40, 47, 53
- **≥1/2 models**: (32 numbers) 02, 06, 08, 09, 10, 11, 14, 18, 19, 20, 22, 23, 24, 33, 35, 39, 40, 42, 47, 48, 50, 51, 53, 54, 57, 60, 64, 65, 69, 75, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
