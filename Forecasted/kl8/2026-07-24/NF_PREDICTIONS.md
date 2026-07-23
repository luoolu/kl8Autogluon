# KL8 NeuralForecast Predictions — 2026-07-24

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2015 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 09 | 11 | 14 | 21 | 25 | 26 | 33 | 38 | 43 | 50 | 56 | 60 | 63 | 68 | 72 | 73 | 76 | 77 | 79 | 80 |
| **PatchTST_MAE** | 06 | 11 | 12 | 15 | 19 | 23 | 29 | 42 | 45 | 46 | 54 | 59 | 61 | 66 | 67 | 69 | 72 | 73 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 11, 72, 73, 80
- **≥1/2 models**: (36 numbers) 06, 09, 11, 12, 14, 15, 19, 21, 23, 25, 26, 29, 33, 38, 42, 43, 45, 46, 50, 54, 56, 59, 60, 61, 63, 66, 67, 68, 69, 72, 73, 76, 77, 78, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
