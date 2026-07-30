# KL8 NeuralForecast Predictions — 2026-07-31

Models: NeuralForecast — DeepAR (Bernoulli) + NHITS + PatchTST

Training rows used: 2022 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

> **Persistence echo guard**: skipped model(s) whose top-20 exactly copied the latest known draw: `NHITS_MAE`.


| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 06 | 10 | 11 | 15 | 22 | 23 | 25 | 28 | 33 | 38 | 57 | 58 | 63 | 65 | 69 | 77 | 78 | 80 |
| **PatchTST_MAE** | 02 | 06 | 12 | 17 | 18 | 19 | 27 | 29 | 30 | 32 | 37 | 40 | 42 | 45 | 46 | 61 | 62 | 67 | 71 | 75 |


## Cross-model consensus

- **≥2/2 models**: (1 numbers) 06
- **≥1/2 models**: (39 numbers) 01, 02, 03, 06, 10, 11, 12, 15, 17, 18, 19, 22, 23, 25, 27, 28, 29, 30, 32, 33, 37, 38, 40, 42, 45, 46, 57, 58, 61, 62, 63, 65, 67, 69, 71, 75, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
