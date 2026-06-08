# KL8 NeuralForecast Predictions — 2026-06-09

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1970 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 08 | 09 | 16 | 19 | 20 | 21 | 25 | 29 | 32 | 42 | 46 | 49 | 51 | 53 | 57 | 60 | 63 | 73 | 80 |
| **PatchTST_MAE** | 02 | 06 | 10 | 11 | 12 | 14 | 17 | 19 | 23 | 30 | 31 | 33 | 37 | 38 | 47 | 50 | 52 | 64 | 72 | 77 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 06, 19
- **≥1/2 models**: (38 numbers) 02, 06, 08, 09, 10, 11, 12, 14, 16, 17, 19, 20, 21, 23, 25, 29, 30, 31, 32, 33, 37, 38, 42, 46, 47, 49, 50, 51, 52, 53, 57, 60, 63, 64, 72, 73, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
