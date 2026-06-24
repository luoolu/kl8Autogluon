# KL8 NeuralForecast Predictions — 2026-06-20

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1981 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 05 | 08 | 11 | 15 | 17 | 20 | 29 | 39 | 42 | 46 | 49 | 51 | 54 | 58 | 61 | 62 | 63 | 71 | 73 | 80 |
| **PatchTST_MAE** | 04 | 10 | 12 | 17 | 18 | 37 | 38 | 41 | 44 | 47 | 54 | 56 | 58 | 60 | 66 | 69 | 70 | 72 | 77 | 78 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 17, 54, 58
- **≥1/2 models**: (37 numbers) 04, 05, 08, 10, 11, 12, 15, 17, 18, 20, 29, 37, 38, 39, 41, 42, 44, 46, 47, 49, 51, 54, 56, 58, 60, 61, 62, 63, 66, 69, 70, 71, 72, 73, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
