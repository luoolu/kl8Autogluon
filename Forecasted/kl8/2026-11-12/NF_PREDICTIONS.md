# KL8 NeuralForecast Predictions — 2026-11-12

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2122 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 12 | 13 | 20 | 23 | 25 | 28 | 30 | 31 | 35 | 42 | 43 | 45 | 46 | 48 | 49 | 57 | 63 | 72 | 79 |
| **PatchTST_Bernoulli** | 01 | 11 | 13 | 17 | 20 | 23 | 37 | 38 | 46 | 48 | 49 | 53 | 57 | 62 | 63 | 65 | 74 | 77 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 13, 20, 23, 46, 48, 49, 57, 63, 79
- **≥1/2 models**: (31 numbers) 01, 08, 11, 12, 13, 17, 20, 23, 25, 28, 30, 31, 35, 37, 38, 42, 43, 45, 46, 48, 49, 53, 57, 62, 63, 65, 72, 74, 77, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
