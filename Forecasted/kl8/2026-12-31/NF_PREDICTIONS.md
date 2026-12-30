# KL8 NeuralForecast Predictions — 2026-12-31

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2171 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 10 | 18 | 19 | 23 | 26 | 28 | 29 | 30 | 35 | 49 | 58 | 61 | 64 | 65 | 68 | 70 | 72 | 76 |
| **PatchTST_Bernoulli** | 06 | 14 | 15 | 25 | 29 | 40 | 41 | 49 | 50 | 51 | 53 | 61 | 64 | 65 | 66 | 70 | 71 | 72 | 75 | 76 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 29, 49, 61, 64, 65, 70, 72, 76
- **≥1/2 models**: (32 numbers) 01, 06, 08, 10, 14, 15, 18, 19, 23, 25, 26, 28, 29, 30, 35, 40, 41, 49, 50, 51, 53, 58, 61, 64, 65, 66, 68, 70, 71, 72, 75, 76


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
