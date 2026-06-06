# KL8 NeuralForecast Predictions — 2026-06-07

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1968 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 13 | 16 | 17 | 19 | 25 | 26 | 28 | 32 | 33 | 42 | 46 | 49 | 51 | 57 | 58 | 62 | 73 | 80 |
| **PatchTST_MAE** | 02 | 06 | 09 | 10 | 11 | 14 | 17 | 19 | 23 | 24 | 28 | 38 | 39 | 50 | 51 | 52 | 53 | 60 | 77 | 79 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 17, 19, 28, 51
- **≥1/2 models**: (36 numbers) 01, 02, 06, 08, 09, 10, 11, 13, 14, 16, 17, 19, 23, 24, 25, 26, 28, 32, 33, 38, 39, 42, 46, 49, 50, 51, 52, 53, 57, 58, 60, 62, 73, 77, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
