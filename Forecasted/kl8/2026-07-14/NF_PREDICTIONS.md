# KL8 NeuralForecast Predictions — 2026-07-14

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2005 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 06 | 10 | 12 | 14 | 15 | 19 | 28 | 29 | 42 | 49 | 53 | 59 | 65 | 68 | 69 | 72 | 73 | 77 | 78 |
| **PatchTST_MAE** | 03 | 06 | 07 | 09 | 10 | 11 | 12 | 16 | 19 | 21 | 25 | 27 | 33 | 39 | 59 | 64 | 69 | 72 | 73 | 77 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 06, 10, 12, 19, 59, 69, 72, 73, 77
- **≥1/2 models**: (31 numbers) 01, 03, 06, 07, 09, 10, 11, 12, 14, 15, 16, 19, 21, 25, 27, 28, 29, 33, 39, 42, 49, 53, 59, 64, 65, 68, 69, 72, 73, 77, 78


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
