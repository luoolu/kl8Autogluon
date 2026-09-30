# KL8 NeuralForecast Predictions — 2026-10-01

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2084 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 04 | 05 | 08 | 10 | 18 | 29 | 34 | 39 | 41 | 43 | 47 | 53 | 58 | 65 | 68 | 69 | 70 | 71 | 77 |
| **PatchTST_MAE** | 02 | 04 | 07 | 08 | 10 | 13 | 24 | 31 | 33 | 50 | 51 | 54 | 61 | 62 | 65 | 72 | 73 | 74 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 04, 08, 10, 65
- **≥1/2 models**: (36 numbers) 02, 03, 04, 05, 07, 08, 10, 13, 18, 24, 29, 31, 33, 34, 39, 41, 43, 47, 50, 51, 53, 54, 58, 61, 62, 65, 68, 69, 70, 71, 72, 73, 74, 76, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
