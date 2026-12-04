# KL8 NeuralForecast Predictions — 2026-12-05

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2145 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 05 | 06 | 08 | 14 | 22 | 26 | 30 | 32 | 40 | 44 | 45 | 46 | 48 | 50 | 51 | 55 | 70 | 78 |
| **PatchTST_Bernoulli** | 01 | 05 | 12 | 29 | 39 | 40 | 41 | 46 | 47 | 57 | 58 | 59 | 60 | 61 | 64 | 66 | 68 | 70 | 73 | 78 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 05, 40, 46, 70, 78
- **≥1/2 models**: (35 numbers) 01, 02, 03, 05, 06, 08, 12, 14, 22, 26, 29, 30, 32, 39, 40, 41, 44, 45, 46, 47, 48, 50, 51, 55, 57, 58, 59, 60, 61, 64, 66, 68, 70, 73, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
