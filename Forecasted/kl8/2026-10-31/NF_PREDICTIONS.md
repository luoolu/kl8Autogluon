# KL8 NeuralForecast Predictions — 2026-10-31

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2110 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 09 | 16 | 19 | 25 | 28 | 34 | 36 | 47 | 50 | 53 | 56 | 58 | 61 | 69 | 75 | 78 | 79 | 80 |
| **PatchTST_MAE** | 01 | 05 | 07 | 08 | 09 | 11 | 16 | 17 | 22 | 27 | 34 | 36 | 41 | 56 | 58 | 66 | 68 | 72 | 73 | 76 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 05, 09, 16, 34, 36, 56, 58
- **≥1/2 models**: (33 numbers) 01, 03, 05, 07, 08, 09, 11, 16, 17, 19, 22, 25, 27, 28, 34, 36, 41, 47, 50, 53, 56, 58, 61, 66, 68, 69, 72, 73, 75, 76, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
