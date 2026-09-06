# KL8 NeuralForecast Predictions — 2026-09-07

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2060 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 07 | 10 | 25 | 28 | 33 | 34 | 35 | 36 | 38 | 39 | 40 | 42 | 46 | 49 | 58 | 59 | 67 | 71 |
| **PatchTST_MAE** | 14 | 17 | 19 | 20 | 21 | 26 | 28 | 35 | 36 | 37 | 44 | 47 | 51 | 54 | 55 | 61 | 65 | 68 | 77 | 79 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 28, 35, 36
- **≥1/2 models**: (37 numbers) 03, 05, 07, 10, 14, 17, 19, 20, 21, 25, 26, 28, 33, 34, 35, 36, 37, 38, 39, 40, 42, 44, 46, 47, 49, 51, 54, 55, 58, 59, 61, 65, 67, 68, 71, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
