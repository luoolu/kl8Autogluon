# KL8 NeuralForecast Predictions — 2026-07-25

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2016 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 09 | 11 | 21 | 26 | 33 | 36 | 38 | 43 | 50 | 56 | 58 | 60 | 63 | 68 | 72 | 73 | 76 | 77 | 79 | 80 |
| **PatchTST_MAE** | 01 | 06 | 07 | 10 | 12 | 18 | 27 | 30 | 32 | 33 | 37 | 40 | 42 | 46 | 49 | 59 | 64 | 69 | 73 | 75 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 33, 73
- **≥1/2 models**: (38 numbers) 01, 06, 07, 09, 10, 11, 12, 18, 21, 26, 27, 30, 32, 33, 36, 37, 38, 40, 42, 43, 46, 49, 50, 56, 58, 59, 60, 63, 64, 68, 69, 72, 73, 75, 76, 77, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
