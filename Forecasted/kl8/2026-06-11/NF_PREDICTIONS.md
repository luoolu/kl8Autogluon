# KL8 NeuralForecast Predictions — 2026-06-11

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1972 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 09 | 13 | 16 | 17 | 19 | 20 | 25 | 32 | 40 | 43 | 46 | 50 | 51 | 57 | 62 | 63 | 64 | 66 | 80 |
| **PatchTST_MAE** | 02 | 04 | 06 | 10 | 11 | 12 | 14 | 18 | 19 | 21 | 24 | 37 | 38 | 49 | 50 | 52 | 53 | 70 | 75 | 77 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 19, 50
- **≥1/2 models**: (38 numbers) 02, 04, 06, 08, 09, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 24, 25, 32, 37, 38, 40, 43, 46, 49, 50, 51, 52, 53, 57, 62, 63, 64, 66, 70, 75, 77, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
