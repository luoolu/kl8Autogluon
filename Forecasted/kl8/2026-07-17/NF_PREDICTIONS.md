# KL8 NeuralForecast Predictions — 2026-07-17

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2008 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 04 | 06 | 10 | 11 | 12 | 15 | 28 | 42 | 45 | 48 | 57 | 58 | 65 | 66 | 69 | 71 | 73 | 78 | 80 |
| **PatchTST_MAE** | 01 | 10 | 11 | 12 | 15 | 21 | 25 | 27 | 30 | 33 | 38 | 55 | 59 | 61 | 62 | 69 | 72 | 73 | 77 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 01, 10, 11, 12, 15, 69, 73, 80
- **≥1/2 models**: (32 numbers) 01, 04, 06, 10, 11, 12, 15, 21, 25, 27, 28, 30, 33, 38, 42, 45, 48, 55, 57, 58, 59, 61, 62, 65, 66, 69, 71, 72, 73, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
