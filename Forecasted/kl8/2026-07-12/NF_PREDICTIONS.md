# KL8 NeuralForecast Predictions — 2026-07-12

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2003 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 04 | 08 | 09 | 16 | 17 | 21 | 24 | 25 | 31 | 33 | 34 | 40 | 41 | 51 | 57 | 58 | 66 | 70 | 74 |
| **PatchTST_MAE** | 01 | 02 | 11 | 12 | 17 | 23 | 25 | 27 | 30 | 31 | 33 | 39 | 48 | 53 | 54 | 55 | 61 | 63 | 68 | 73 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 17, 25, 31, 33
- **≥1/2 models**: (36 numbers) 01, 02, 03, 04, 08, 09, 11, 12, 16, 17, 21, 23, 24, 25, 27, 30, 31, 33, 34, 39, 40, 41, 48, 51, 53, 54, 55, 57, 58, 61, 63, 66, 68, 70, 73, 74


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
