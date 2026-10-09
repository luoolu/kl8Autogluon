# KL8 NeuralForecast Predictions — 2026-10-10

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2089 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 09 | 16 | 20 | 21 | 25 | 30 | 34 | 36 | 37 | 42 | 45 | 48 | 54 | 56 | 64 | 73 | 77 | 79 | 80 |
| **PatchTST_MAE** | 02 | 04 | 06 | 07 | 13 | 26 | 31 | 35 | 45 | 48 | 49 | 50 | 52 | 54 | 59 | 62 | 72 | 73 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 07, 45, 48, 54, 73, 79, 80
- **≥1/2 models**: (33 numbers) 02, 04, 06, 07, 09, 13, 16, 20, 21, 25, 26, 30, 31, 34, 35, 36, 37, 42, 45, 48, 49, 50, 52, 54, 56, 59, 62, 64, 72, 73, 77, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
