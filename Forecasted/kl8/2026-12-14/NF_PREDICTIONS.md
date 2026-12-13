# KL8 NeuralForecast Predictions — 2026-12-14

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2154 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 08 | 11 | 14 | 20 | 23 | 25 | 29 | 38 | 40 | 44 | 46 | 49 | 58 | 71 | 72 | 75 | 76 | 78 | 79 |
| **PatchTST_Bernoulli** | 01 | 11 | 18 | 23 | 25 | 33 | 34 | 35 | 38 | 41 | 42 | 43 | 49 | 64 | 67 | 71 | 72 | 74 | 75 | 80 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 11, 23, 25, 38, 49, 71, 72, 75
- **≥1/2 models**: (32 numbers) 01, 03, 08, 11, 14, 18, 20, 23, 25, 29, 33, 34, 35, 38, 40, 41, 42, 43, 44, 46, 49, 58, 64, 67, 71, 72, 74, 75, 76, 78, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
