# KL8 NeuralForecast Predictions — 2026-06-17

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1978 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 14 | 15 | 17 | 21 | 23 | 28 | 35 | 37 | 40 | 45 | 47 | 50 | 52 | 53 | 59 | 60 | 74 | 78 | 79 |
| **PatchTST_MAE** | 02 | 03 | 04 | 06 | 07 | 10 | 11 | 12 | 14 | 17 | 18 | 27 | 30 | 37 | 38 | 42 | 44 | 49 | 54 | 77 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 04, 14, 17, 37
- **≥1/2 models**: (36 numbers) 02, 03, 04, 06, 07, 10, 11, 12, 14, 15, 17, 18, 21, 23, 27, 28, 30, 35, 37, 38, 40, 42, 44, 45, 47, 49, 50, 52, 53, 54, 59, 60, 74, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
