# KL8 NeuralForecast Predictions — 2026-11-09

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2119 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 07 | 09 | 21 | 22 | 26 | 33 | 37 | 40 | 44 | 45 | 52 | 53 | 55 | 62 | 64 | 70 | 77 | 78 | 80 |
| **PatchTST_Bernoulli** | 02 | 04 | 14 | 15 | 19 | 21 | 24 | 26 | 32 | 33 | 38 | 40 | 42 | 46 | 59 | 61 | 64 | 65 | 67 | 68 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 21, 26, 33, 40, 64
- **≥1/2 models**: (35 numbers) 01, 02, 04, 07, 09, 14, 15, 19, 21, 22, 24, 26, 32, 33, 37, 38, 40, 42, 44, 45, 46, 52, 53, 55, 59, 61, 62, 64, 65, 67, 68, 70, 77, 78, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
