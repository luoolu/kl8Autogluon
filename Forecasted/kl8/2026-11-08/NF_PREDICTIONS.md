# KL8 NeuralForecast Predictions — 2026-11-08

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2118 draws


Time index: original KL8 issue number (`issue`) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 09 | 14 | 22 | 26 | 27 | 28 | 30 | 31 | 37 | 39 | 40 | 41 | 53 | 55 | 59 | 69 | 70 | 80 |
| **PatchTST_Bernoulli** | 05 | 11 | 13 | 14 | 20 | 21 | 22 | 26 | 28 | 34 | 46 | 50 | 54 | 58 | 60 | 65 | 66 | 68 | 76 | 79 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 14, 22, 26, 28
- **≥1/2 models**: (36 numbers) 01, 05, 08, 09, 11, 13, 14, 20, 21, 22, 26, 27, 28, 30, 31, 34, 37, 39, 40, 41, 46, 50, 53, 54, 55, 58, 59, 60, 65, 66, 68, 69, 70, 76, 79, 80


> **Preview signal — not yet integrated into SOTA recommender.** DeepAR / NHITS / PatchTST are deep models with very different inductive biases from BiLSTM / mLSTM. We accumulate ≥30 days of history before deciding whether they add value beyond E88 SOTA.
