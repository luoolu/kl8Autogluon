# KL8 NeuralForecast Predictions — 2026-07-28

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2019 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 10 | 11 | 15 | 19 | 21 | 25 | 33 | 37 | 38 | 50 | 57 | 59 | 60 | 65 | 68 | 72 | 76 | 77 | 80 |
| **PatchTST_MAE** | 02 | 06 | 12 | 18 | 19 | 23 | 27 | 32 | 42 | 46 | 49 | 51 | 55 | 56 | 59 | 62 | 69 | 73 | 74 | 75 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 19, 59
- **≥1/2 models**: (38 numbers) 01, 02, 06, 10, 11, 12, 15, 18, 19, 21, 23, 25, 27, 32, 33, 37, 38, 42, 46, 49, 50, 51, 55, 56, 57, 59, 60, 62, 65, 68, 69, 72, 73, 74, 75, 76, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
