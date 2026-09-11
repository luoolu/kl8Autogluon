# KL8 NeuralForecast Predictions — 2026-09-12

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2065 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 06 | 09 | 16 | 18 | 21 | 32 | 37 | 39 | 40 | 52 | 53 | 55 | 63 | 64 | 68 | 69 | 70 | 77 |
| **PatchTST_MAE** | 04 | 08 | 09 | 15 | 21 | 37 | 44 | 46 | 47 | 50 | 53 | 55 | 56 | 61 | 63 | 64 | 65 | 68 | 75 | 79 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 09, 21, 37, 53, 55, 63, 64, 68
- **≥1/2 models**: (32 numbers) 01, 02, 04, 06, 08, 09, 15, 16, 18, 21, 32, 37, 39, 40, 44, 46, 47, 50, 52, 53, 55, 56, 61, 63, 64, 65, 68, 69, 70, 75, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
