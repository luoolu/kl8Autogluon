# KL8 NeuralForecast Predictions — 2026-10-07

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2086 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 04 | 08 | 18 | 29 | 32 | 38 | 40 | 41 | 43 | 52 | 53 | 57 | 58 | 65 | 68 | 69 | 74 | 76 |
| **PatchTST_MAE** | 02 | 04 | 07 | 09 | 12 | 13 | 23 | 31 | 34 | 35 | 36 | 50 | 51 | 59 | 61 | 62 | 73 | 77 | 78 | 79 |


## Cross-model consensus

- **≥2/2 models**: (1 numbers) 04
- **≥1/2 models**: (39 numbers) 01, 02, 03, 04, 07, 08, 09, 12, 13, 18, 23, 29, 31, 32, 34, 35, 36, 38, 40, 41, 43, 50, 51, 52, 53, 57, 58, 59, 61, 62, 65, 68, 69, 73, 74, 76, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
