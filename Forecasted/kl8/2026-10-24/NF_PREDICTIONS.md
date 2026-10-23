# KL8 NeuralForecast Predictions — 2026-10-24

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2103 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 05 | 08 | 11 | 17 | 19 | 27 | 30 | 32 | 38 | 43 | 53 | 58 | 66 | 69 | 70 | 71 | 72 | 74 | 75 |
| **PatchTST_MAE** | 02 | 08 | 09 | 14 | 15 | 22 | 23 | 27 | 31 | 32 | 35 | 40 | 41 | 43 | 44 | 45 | 63 | 68 | 73 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 08, 27, 32, 43
- **≥1/2 models**: (36 numbers) 01, 02, 05, 08, 09, 11, 14, 15, 17, 19, 22, 23, 27, 30, 31, 32, 35, 38, 40, 41, 43, 44, 45, 53, 58, 63, 66, 68, 69, 70, 71, 72, 73, 74, 75, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
