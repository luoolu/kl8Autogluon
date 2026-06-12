# KL8 NeuralForecast Predictions — 2026-05-29

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1959 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 07 | 36 | 38 | 39 | 41 | 43 | 44 | 45 | 46 | 52 | 54 | 58 | 61 | 68 | 69 | 76 | 78 | 80 |
| **PatchTST_MAE** | 02 | 06 | 08 | 11 | 14 | 19 | 26 | 28 | 33 | 39 | 43 | 47 | 53 | 57 | 60 | 63 | 66 | 76 | 77 | 78 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 39, 43, 76, 78
- **≥1/2 models**: (36 numbers) 02, 03, 05, 06, 07, 08, 11, 14, 19, 26, 28, 33, 36, 38, 39, 41, 43, 44, 45, 46, 47, 52, 53, 54, 57, 58, 60, 61, 63, 66, 68, 69, 76, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
