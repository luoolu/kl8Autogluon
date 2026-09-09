# KL8 NeuralForecast Predictions — 2026-09-10

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2063 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 09 | 16 | 20 | 21 | 32 | 37 | 39 | 52 | 53 | 55 | 62 | 63 | 66 | 68 | 69 | 70 | 72 | 77 |
| **PatchTST_MAE** | 17 | 19 | 20 | 28 | 32 | 36 | 37 | 42 | 44 | 50 | 52 | 53 | 55 | 56 | 61 | 62 | 63 | 64 | 68 | 75 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 20, 32, 37, 52, 53, 55, 62, 63, 68
- **≥1/2 models**: (31 numbers) 02, 06, 09, 16, 17, 19, 20, 21, 28, 32, 36, 37, 39, 42, 44, 50, 52, 53, 55, 56, 61, 62, 63, 64, 66, 68, 69, 70, 72, 75, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
