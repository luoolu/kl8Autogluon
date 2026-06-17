# KL8 NeuralForecast Predictions — 2026-06-18

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1979 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 04 | 10 | 14 | 21 | 22 | 26 | 30 | 31 | 33 | 35 | 36 | 40 | 41 | 47 | 50 | 52 | 53 | 60 | 74 |
| **PatchTST_MAE** | 07 | 10 | 11 | 12 | 18 | 23 | 24 | 37 | 38 | 47 | 49 | 50 | 54 | 59 | 63 | 65 | 69 | 75 | 77 | 79 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 10, 47, 50
- **≥1/2 models**: (37 numbers) 02, 04, 07, 10, 11, 12, 14, 18, 21, 22, 23, 24, 26, 30, 31, 33, 35, 36, 37, 38, 40, 41, 47, 49, 50, 52, 53, 54, 59, 60, 63, 65, 69, 74, 75, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
