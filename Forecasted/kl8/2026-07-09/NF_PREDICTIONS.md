# KL8 NeuralForecast Predictions — 2026-07-09

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2000 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 10 | 11 | 15 | 20 | 21 | 29 | 32 | 33 | 36 | 49 | 54 | 59 | 62 | 67 | 72 | 75 | 77 | 79 | 80 |
| **PatchTST_MAE** | 02 | 08 | 09 | 16 | 20 | 21 | 27 | 30 | 31 | 33 | 39 | 40 | 43 | 44 | 49 | 61 | 62 | 73 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 20, 21, 33, 49, 62, 80
- **≥1/2 models**: (34 numbers) 02, 07, 08, 09, 10, 11, 15, 16, 20, 21, 27, 29, 30, 31, 32, 33, 36, 39, 40, 43, 44, 49, 54, 59, 61, 62, 67, 72, 73, 75, 76, 77, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
