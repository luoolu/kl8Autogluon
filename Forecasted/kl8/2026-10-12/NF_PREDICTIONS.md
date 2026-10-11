# KL8 NeuralForecast Predictions — 2026-10-12

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2091 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 07 | 09 | 16 | 25 | 27 | 35 | 39 | 40 | 41 | 42 | 44 | 45 | 46 | 48 | 59 | 60 | 68 | 73 | 77 |
| **PatchTST_MAE** | 02 | 06 | 07 | 09 | 16 | 21 | 35 | 42 | 44 | 48 | 50 | 54 | 60 | 61 | 66 | 68 | 72 | 73 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (10 numbers) 07, 09, 16, 35, 42, 44, 48, 60, 68, 73
- **≥1/2 models**: (30 numbers) 02, 03, 06, 07, 09, 16, 21, 25, 27, 35, 39, 40, 41, 42, 44, 45, 46, 48, 50, 54, 59, 60, 61, 66, 68, 72, 73, 77, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
