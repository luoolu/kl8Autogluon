# KL8 NeuralForecast Predictions — 2026-08-26

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2048 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 06 | 19 | 20 | 25 | 27 | 34 | 35 | 36 | 40 | 41 | 43 | 50 | 54 | 57 | 68 | 75 | 76 | 79 |
| **PatchTST_MAE** | 03 | 04 | 10 | 12 | 18 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 35 | 45 | 47 | 48 | 51 | 67 | 74 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 03, 20, 25, 35
- **≥1/2 models**: (36 numbers) 03, 04, 05, 06, 10, 12, 18, 19, 20, 21, 22, 24, 25, 27, 28, 33, 34, 35, 36, 40, 41, 43, 45, 47, 48, 50, 51, 54, 57, 67, 68, 74, 75, 76, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
