# KL8 NeuralForecast Predictions — 2026-11-30

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2140 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 18 | 24 | 28 | 29 | 33 | 39 | 47 | 48 | 51 | 52 | 54 | 57 | 58 | 63 | 64 | 67 | 75 |
| **PatchTST_Bernoulli** | 01 | 05 | 16 | 18 | 24 | 25 | 27 | 28 | 29 | 33 | 38 | 41 | 54 | 58 | 60 | 61 | 67 | 68 | 73 | 75 |


## Cross-model consensus

- **≥2/2 models**: (10 numbers) 01, 18, 24, 28, 29, 33, 54, 58, 67, 75
- **≥1/2 models**: (30 numbers) 01, 02, 04, 05, 16, 18, 24, 25, 27, 28, 29, 33, 38, 39, 41, 47, 48, 51, 52, 54, 57, 58, 60, 61, 63, 64, 67, 68, 73, 75


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
