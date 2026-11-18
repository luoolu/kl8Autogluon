# KL8 NeuralForecast Predictions — 2026-11-19

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2129 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 06 | 07 | 13 | 16 | 19 | 21 | 22 | 24 | 32 | 33 | 40 | 42 | 43 | 47 | 50 | 60 | 62 | 64 | 75 |
| **PatchTST_Bernoulli** | 01 | 17 | 18 | 20 | 22 | 23 | 25 | 30 | 33 | 39 | 40 | 45 | 47 | 48 | 50 | 55 | 57 | 64 | 65 | 71 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 22, 33, 40, 47, 50, 64
- **≥1/2 models**: (34 numbers) 01, 02, 06, 07, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30, 32, 33, 39, 40, 42, 43, 45, 47, 48, 50, 55, 57, 60, 62, 64, 65, 71, 75


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
