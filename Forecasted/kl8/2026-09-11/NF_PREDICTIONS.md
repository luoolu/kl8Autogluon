# KL8 NeuralForecast Predictions — 2026-09-11

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2064 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 09 | 16 | 17 | 18 | 20 | 27 | 32 | 33 | 37 | 39 | 40 | 52 | 53 | 55 | 63 | 66 | 69 | 77 |
| **PatchTST_MAE** | 03 | 09 | 15 | 17 | 19 | 20 | 21 | 28 | 36 | 37 | 44 | 47 | 50 | 53 | 55 | 61 | 64 | 67 | 68 | 75 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 09, 17, 20, 37, 53, 55
- **≥1/2 models**: (34 numbers) 02, 03, 06, 09, 15, 16, 17, 18, 19, 20, 21, 27, 28, 32, 33, 36, 37, 39, 40, 44, 47, 50, 52, 53, 55, 61, 63, 64, 66, 67, 68, 69, 75, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
