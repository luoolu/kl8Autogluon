# KL8 NeuralForecast Predictions — 2026-08-31

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2053 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 05 | 06 | 07 | 10 | 18 | 19 | 20 | 21 | 22 | 25 | 43 | 45 | 49 | 58 | 70 | 71 | 72 | 80 |
| **PatchTST_MAE** | 03 | 05 | 07 | 09 | 18 | 20 | 21 | 28 | 32 | 33 | 34 | 35 | 36 | 41 | 47 | 51 | 54 | 57 | 61 | 69 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 03, 05, 07, 18, 20, 21
- **≥1/2 models**: (34 numbers) 02, 03, 05, 06, 07, 09, 10, 18, 19, 20, 21, 22, 25, 28, 32, 33, 34, 35, 36, 41, 43, 45, 47, 49, 51, 54, 57, 58, 61, 69, 70, 71, 72, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
