# KL8 NeuralForecast Predictions — 2026-10-08

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2087 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 08 | 10 | 18 | 28 | 29 | 38 | 40 | 41 | 43 | 49 | 53 | 58 | 65 | 68 | 69 | 70 | 71 | 74 | 76 |
| **PatchTST_MAE** | 02 | 04 | 07 | 08 | 09 | 13 | 23 | 31 | 33 | 35 | 44 | 50 | 51 | 54 | 61 | 65 | 66 | 72 | 73 | 77 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 08, 65
- **≥1/2 models**: (38 numbers) 02, 03, 04, 07, 08, 09, 10, 13, 18, 23, 28, 29, 31, 33, 35, 38, 40, 41, 43, 44, 49, 50, 51, 53, 54, 58, 61, 65, 66, 68, 69, 70, 71, 72, 73, 74, 76, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
