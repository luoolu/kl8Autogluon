# KL8 NeuralForecast Predictions — 2026-07-18

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2009 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 05 | 06 | 08 | 16 | 19 | 20 | 21 | 24 | 27 | 31 | 34 | 36 | 47 | 51 | 54 | 58 | 66 | 69 | 70 | 75 |
| **PatchTST_MAE** | 11 | 12 | 18 | 20 | 21 | 23 | 25 | 27 | 33 | 38 | 44 | 56 | 61 | 62 | 65 | 67 | 69 | 72 | 73 | 77 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 20, 21, 27, 69
- **≥1/2 models**: (36 numbers) 05, 06, 08, 11, 12, 16, 18, 19, 20, 21, 23, 24, 25, 27, 31, 33, 34, 36, 38, 44, 47, 51, 54, 56, 58, 61, 62, 65, 66, 67, 69, 70, 72, 73, 75, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
