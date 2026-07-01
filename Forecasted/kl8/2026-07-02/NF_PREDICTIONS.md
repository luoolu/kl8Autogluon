# KL8 NeuralForecast Predictions — 2026-07-02

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 1993 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 09 | 16 | 20 | 21 | 24 | 25 | 27 | 31 | 33 | 36 | 40 | 41 | 43 | 48 | 52 | 55 | 61 | 74 |
| **PatchTST_MAE** | 02 | 05 | 08 | 11 | 16 | 17 | 19 | 20 | 30 | 35 | 37 | 39 | 49 | 51 | 58 | 61 | 63 | 66 | 70 | 76 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 02, 16, 20, 61
- **≥1/2 models**: (36 numbers) 02, 05, 06, 08, 09, 11, 16, 17, 19, 20, 21, 24, 25, 27, 30, 31, 33, 35, 36, 37, 39, 40, 41, 43, 48, 49, 51, 52, 55, 58, 61, 63, 66, 70, 74, 76


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
