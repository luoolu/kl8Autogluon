# KL8 NeuralForecast Predictions — 2026-10-11

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2090 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 08 | 10 | 17 | 18 | 28 | 29 | 38 | 40 | 41 | 47 | 53 | 62 | 65 | 68 | 69 | 71 | 74 | 76 | 80 |
| **PatchTST_MAE** | 01 | 02 | 07 | 09 | 13 | 26 | 30 | 31 | 35 | 44 | 50 | 51 | 54 | 60 | 62 | 72 | 73 | 78 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 62, 80
- **≥1/2 models**: (38 numbers) 01, 02, 04, 07, 08, 09, 10, 13, 17, 18, 26, 28, 29, 30, 31, 35, 38, 40, 41, 44, 47, 50, 51, 53, 54, 60, 62, 65, 68, 69, 71, 72, 73, 74, 76, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
