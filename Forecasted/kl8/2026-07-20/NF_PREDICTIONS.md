# KL8 NeuralForecast Predictions — 2026-07-20

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2011 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 06 | 11 | 18 | 25 | 27 | 28 | 29 | 34 | 42 | 45 | 57 | 58 | 65 | 66 | 67 | 69 | 71 | 75 | 78 |
| **PatchTST_MAE** | 01 | 02 | 03 | 07 | 10 | 11 | 12 | 23 | 30 | 32 | 33 | 42 | 44 | 53 | 59 | 61 | 67 | 69 | 73 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 11, 42, 67, 69
- **≥1/2 models**: (36 numbers) 01, 02, 03, 04, 06, 07, 10, 11, 12, 18, 23, 25, 27, 28, 29, 30, 32, 33, 34, 42, 44, 45, 53, 57, 58, 59, 61, 65, 66, 67, 69, 71, 73, 75, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
