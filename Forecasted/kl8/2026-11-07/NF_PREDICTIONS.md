# KL8 NeuralForecast Predictions — 2026-11-07

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2117 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 10 | 16 | 21 | 24 | 25 | 33 | 35 | 42 | 43 | 45 | 50 | 54 | 56 | 57 | 62 | 64 | 68 | 75 | 77 |
| **PatchTST_Bernoulli** | 03 | 10 | 12 | 14 | 20 | 21 | 24 | 26 | 27 | 28 | 31 | 33 | 41 | 46 | 47 | 51 | 57 | 65 | 77 | 79 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 03, 10, 21, 24, 33, 57, 77
- **≥1/2 models**: (33 numbers) 03, 10, 12, 14, 16, 20, 21, 24, 25, 26, 27, 28, 31, 33, 35, 41, 42, 43, 45, 46, 47, 50, 51, 54, 56, 57, 62, 64, 65, 68, 75, 77, 79


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
