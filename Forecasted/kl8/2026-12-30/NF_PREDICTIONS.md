# KL8 NeuralForecast Predictions — 2026-12-30

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2170 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 06 | 08 | 10 | 11 | 18 | 19 | 23 | 29 | 44 | 53 | 54 | 61 | 63 | 65 | 68 | 72 | 74 | 78 |
| **PatchTST_Bernoulli** | 01 | 24 | 36 | 40 | 41 | 43 | 44 | 45 | 46 | 50 | 51 | 53 | 60 | 63 | 66 | 68 | 69 | 70 | 73 | 74 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 01, 44, 53, 63, 68, 74
- **≥1/2 models**: (34 numbers) 01, 03, 06, 08, 10, 11, 18, 19, 23, 24, 29, 36, 40, 41, 43, 44, 45, 46, 50, 51, 53, 54, 60, 61, 63, 65, 66, 68, 69, 70, 72, 73, 74, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
