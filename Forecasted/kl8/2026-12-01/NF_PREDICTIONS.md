# KL8 NeuralForecast Predictions — 2026-12-01

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2141 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 09 | 10 | 13 | 14 | 15 | 20 | 21 | 30 | 32 | 34 | 44 | 46 | 49 | 50 | 55 | 56 | 65 | 66 | 71 |
| **PatchTST_Bernoulli** | 01 | 02 | 03 | 10 | 20 | 23 | 38 | 39 | 43 | 50 | 55 | 58 | 61 | 65 | 67 | 68 | 69 | 73 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 10, 20, 50, 55, 65
- **≥1/2 models**: (35 numbers) 01, 02, 03, 07, 09, 10, 13, 14, 15, 20, 21, 23, 30, 32, 34, 38, 39, 43, 44, 46, 49, 50, 55, 56, 58, 61, 65, 66, 67, 68, 69, 71, 73, 76, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
