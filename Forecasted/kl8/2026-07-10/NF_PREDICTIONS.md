# KL8 NeuralForecast Predictions — 2026-07-10

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2001 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 06 | 08 | 09 | 17 | 18 | 24 | 25 | 28 | 31 | 41 | 48 | 57 | 58 | 60 | 65 | 66 | 74 |
| **PatchTST_MAE** | 01 | 02 | 05 | 08 | 12 | 16 | 19 | 23 | 27 | 30 | 33 | 37 | 39 | 41 | 54 | 56 | 61 | 73 | 76 | 77 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 02, 08, 41
- **≥1/2 models**: (37 numbers) 01, 02, 03, 04, 05, 06, 08, 09, 12, 16, 17, 18, 19, 23, 24, 25, 27, 28, 30, 31, 33, 37, 39, 41, 48, 54, 56, 57, 58, 60, 61, 65, 66, 73, 74, 76, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
