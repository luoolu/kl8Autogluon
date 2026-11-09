# KL8 NeuralForecast Predictions — 2026-11-10

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2120 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 07 | 13 | 20 | 21 | 25 | 33 | 35 | 36 | 42 | 43 | 45 | 48 | 49 | 50 | 54 | 57 | 64 | 76 | 77 |
| **PatchTST_Bernoulli** | 08 | 15 | 20 | 21 | 24 | 25 | 30 | 32 | 38 | 44 | 48 | 49 | 51 | 57 | 59 | 65 | 67 | 70 | 71 | 72 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 20, 21, 25, 48, 49, 57
- **≥1/2 models**: (34 numbers) 02, 07, 08, 13, 15, 20, 21, 24, 25, 30, 32, 33, 35, 36, 38, 42, 43, 44, 45, 48, 49, 50, 51, 54, 57, 59, 64, 65, 67, 70, 71, 72, 76, 77


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
