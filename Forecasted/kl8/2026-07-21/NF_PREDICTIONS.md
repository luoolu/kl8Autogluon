# KL8 NeuralForecast Predictions — 2026-07-21

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2012 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 18 | 23 | 25 | 27 | 29 | 32 | 34 | 42 | 45 | 57 | 58 | 65 | 67 | 69 | 71 | 75 | 78 |
| **PatchTST_MAE** | 01 | 05 | 06 | 11 | 12 | 15 | 23 | 28 | 32 | 33 | 42 | 45 | 55 | 59 | 69 | 71 | 72 | 73 | 77 | 80 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 23, 32, 42, 45, 69, 71
- **≥1/2 models**: (34 numbers) 01, 02, 03, 04, 05, 06, 11, 12, 15, 18, 23, 25, 27, 28, 29, 32, 33, 34, 42, 45, 55, 57, 58, 59, 65, 67, 69, 71, 72, 73, 75, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
