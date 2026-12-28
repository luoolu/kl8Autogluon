# KL8 NeuralForecast Predictions — 2026-12-29

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2169 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 08 | 10 | 11 | 18 | 35 | 43 | 44 | 54 | 61 | 62 | 63 | 64 | 65 | 68 | 72 | 74 | 76 | 78 |
| **PatchTST_Bernoulli** | 11 | 21 | 22 | 26 | 27 | 35 | 42 | 44 | 45 | 48 | 53 | 54 | 59 | 60 | 61 | 62 | 66 | 69 | 71 | 79 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 11, 35, 44, 54, 61, 62
- **≥1/2 models**: (34 numbers) 01, 03, 08, 10, 11, 18, 21, 22, 26, 27, 35, 42, 43, 44, 45, 48, 53, 54, 59, 60, 61, 62, 63, 64, 65, 66, 68, 69, 71, 72, 74, 76, 78, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
