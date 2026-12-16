# KL8 NeuralForecast Predictions — 2026-12-17

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2157 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 08 | 11 | 14 | 20 | 23 | 25 | 26 | 40 | 44 | 45 | 46 | 49 | 53 | 62 | 68 | 70 | 78 | 79 | 80 |
| **PatchTST_Bernoulli** | 04 | 08 | 16 | 18 | 26 | 27 | 30 | 33 | 40 | 41 | 45 | 47 | 54 | 58 | 59 | 61 | 64 | 66 | 72 | 74 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 08, 26, 40, 45
- **≥1/2 models**: (36 numbers) 03, 04, 08, 11, 14, 16, 18, 20, 23, 25, 26, 27, 30, 33, 40, 41, 44, 45, 46, 47, 49, 53, 54, 58, 59, 61, 62, 64, 66, 68, 70, 72, 74, 78, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
