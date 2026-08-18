# KL8 NeuralForecast Predictions — 2026-08-19

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2041 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 05 | 06 | 07 | 15 | 18 | 19 | 20 | 22 | 24 | 29 | 39 | 41 | 43 | 49 | 62 | 67 | 69 | 72 | 80 |
| **PatchTST_MAE** | 02 | 05 | 10 | 12 | 14 | 17 | 20 | 21 | 23 | 24 | 25 | 35 | 37 | 41 | 45 | 47 | 51 | 71 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 05, 20, 24, 41, 80
- **≥1/2 models**: (35 numbers) 02, 03, 05, 06, 07, 10, 12, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 29, 35, 37, 39, 41, 43, 45, 47, 49, 51, 62, 67, 69, 71, 72, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
