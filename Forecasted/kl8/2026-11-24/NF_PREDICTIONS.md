# KL8 NeuralForecast Predictions — 2026-11-24

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2134 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 09 | 12 | 13 | 18 | 23 | 24 | 34 | 38 | 45 | 47 | 48 | 58 | 60 | 61 | 68 | 72 | 73 | 76 | 78 |
| **PatchTST_Bernoulli** | 04 | 10 | 15 | 24 | 34 | 36 | 37 | 42 | 43 | 45 | 46 | 49 | 55 | 60 | 65 | 71 | 72 | 74 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 24, 34, 45, 60, 72, 76, 78
- **≥1/2 models**: (33 numbers) 02, 04, 09, 10, 12, 13, 15, 18, 23, 24, 34, 36, 37, 38, 42, 43, 45, 46, 47, 48, 49, 55, 58, 60, 61, 65, 68, 71, 72, 73, 74, 76, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
