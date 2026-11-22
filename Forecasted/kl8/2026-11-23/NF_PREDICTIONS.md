# KL8 NeuralForecast Predictions — 2026-11-23

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2133 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 09 | 14 | 17 | 18 | 19 | 21 | 24 | 25 | 31 | 35 | 37 | 40 | 41 | 54 | 57 | 59 | 62 | 64 | 77 |
| **PatchTST_Bernoulli** | 04 | 09 | 13 | 19 | 21 | 32 | 38 | 40 | 41 | 45 | 48 | 50 | 53 | 55 | 61 | 65 | 70 | 72 | 74 | 76 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 09, 19, 21, 40, 41
- **≥1/2 models**: (35 numbers) 04, 06, 09, 13, 14, 17, 18, 19, 21, 24, 25, 31, 32, 35, 37, 38, 40, 41, 45, 48, 50, 53, 54, 55, 57, 59, 61, 62, 64, 65, 70, 72, 74, 76, 77


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
