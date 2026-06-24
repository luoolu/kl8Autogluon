# KL8 NeuralForecast Predictions — 2026-06-25

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1986 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 09 | 13 | 30 | 34 | 35 | 39 | 40 | 46 | 56 | 57 | 58 | 60 | 63 | 69 | 73 | 74 | 76 | 80 |
| **PatchTST_MAE** | 09 | 10 | 12 | 17 | 18 | 31 | 35 | 37 | 38 | 39 | 42 | 44 | 49 | 54 | 57 | 58 | 60 | 65 | 66 | 77 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 09, 35, 39, 57, 58, 60
- **≥1/2 models**: (34 numbers) 01, 08, 09, 10, 12, 13, 17, 18, 30, 31, 34, 35, 37, 38, 39, 40, 42, 44, 46, 49, 54, 56, 57, 58, 60, 63, 65, 66, 69, 73, 74, 76, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
