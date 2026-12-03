# KL8 NeuralForecast Predictions — 2026-12-04

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2144 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 07 | 14 | 22 | 23 | 30 | 32 | 40 | 44 | 45 | 46 | 47 | 49 | 51 | 55 | 56 | 66 | 70 | 77 | 78 |
| **PatchTST_Bernoulli** | 04 | 06 | 07 | 15 | 20 | 22 | 29 | 33 | 43 | 47 | 56 | 59 | 60 | 61 | 66 | 70 | 71 | 72 | 73 | 76 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 06, 07, 22, 47, 56, 66, 70
- **≥1/2 models**: (33 numbers) 04, 06, 07, 14, 15, 20, 22, 23, 29, 30, 32, 33, 40, 43, 44, 45, 46, 47, 49, 51, 55, 56, 59, 60, 61, 66, 70, 71, 72, 73, 76, 77, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
