# KL8 NeuralForecast Predictions — 2026-12-18

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2158 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 05 | 06 | 17 | 22 | 30 | 33 | 34 | 37 | 41 | 42 | 52 | 57 | 59 | 60 | 63 | 64 | 65 | 71 | 75 |
| **PatchTST_Bernoulli** | 01 | 13 | 14 | 15 | 18 | 22 | 25 | 41 | 42 | 43 | 51 | 52 | 54 | 57 | 61 | 63 | 68 | 70 | 71 | 75 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 22, 41, 42, 52, 57, 63, 71, 75
- **≥1/2 models**: (32 numbers) 01, 04, 05, 06, 13, 14, 15, 17, 18, 22, 25, 30, 33, 34, 37, 41, 42, 43, 51, 52, 54, 57, 59, 60, 61, 63, 64, 65, 68, 70, 71, 75


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
