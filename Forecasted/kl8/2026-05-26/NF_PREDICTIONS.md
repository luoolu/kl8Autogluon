# KL8 NeuralForecast Predictions — 2026-05-26

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1956 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 08 | 13 | 18 | 19 | 20 | 21 | 27 | 28 | 29 | 32 | 37 | 38 | 42 | 55 | 57 | 59 | 72 | 73 | 79 |
| **PatchTST_MAE** | 08 | 27 | 29 | 33 | 36 | 38 | 39 | 43 | 47 | 51 | 57 | 59 | 60 | 61 | 62 | 63 | 66 | 67 | 77 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 08, 27, 29, 38, 57, 59
- **≥1/2 models**: (34 numbers) 06, 08, 13, 18, 19, 20, 21, 27, 28, 29, 32, 33, 36, 37, 38, 39, 42, 43, 47, 51, 55, 57, 59, 60, 61, 62, 63, 66, 67, 72, 73, 77, 78, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
