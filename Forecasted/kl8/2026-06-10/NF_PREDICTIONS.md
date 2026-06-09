# KL8 NeuralForecast Predictions — 2026-06-10

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1971 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 05 | 07 | 10 | 12 | 17 | 24 | 38 | 43 | 45 | 50 | 54 | 62 | 69 | 74 | 77 | 78 | 79 |
| **PatchTST_MAE** | 02 | 04 | 07 | 10 | 12 | 14 | 18 | 19 | 23 | 24 | 27 | 50 | 53 | 54 | 57 | 70 | 74 | 75 | 77 | 79 |


## Cross-model consensus

- **≥2/2 models**: (11 numbers) 02, 04, 07, 10, 12, 24, 50, 54, 74, 77, 79
- **≥1/2 models**: (29 numbers) 02, 03, 04, 05, 07, 10, 12, 14, 17, 18, 19, 23, 24, 27, 38, 43, 45, 50, 53, 54, 57, 62, 69, 70, 74, 75, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
