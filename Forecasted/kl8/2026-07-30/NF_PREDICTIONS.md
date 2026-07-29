# KL8 NeuralForecast Predictions — 2026-07-30

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2021 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 08 | 10 | 11 | 12 | 15 | 22 | 23 | 25 | 28 | 33 | 38 | 57 | 65 | 68 | 69 | 77 | 78 | 80 |
| **PatchTST_MAE** | 02 | 06 | 12 | 18 | 27 | 29 | 32 | 35 | 37 | 42 | 44 | 45 | 46 | 51 | 55 | 59 | 62 | 66 | 69 | 75 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 12, 69
- **≥1/2 models**: (38 numbers) 01, 02, 03, 06, 08, 10, 11, 12, 15, 18, 22, 23, 25, 27, 28, 29, 32, 33, 35, 37, 38, 42, 44, 45, 46, 51, 55, 57, 59, 62, 65, 66, 68, 69, 75, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
