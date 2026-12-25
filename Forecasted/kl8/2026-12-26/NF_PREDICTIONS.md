# KL8 NeuralForecast Predictions — 2026-12-26

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2166 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 10 | 11 | 12 | 17 | 25 | 35 | 40 | 43 | 44 | 46 | 47 | 54 | 61 | 62 | 64 | 65 | 72 | 76 | 78 | 79 |
| **PatchTST_Bernoulli** | 01 | 02 | 03 | 29 | 30 | 34 | 35 | 36 | 37 | 41 | 46 | 49 | 50 | 51 | 53 | 56 | 59 | 64 | 65 | 70 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 35, 46, 64, 65
- **≥1/2 models**: (36 numbers) 01, 02, 03, 10, 11, 12, 17, 25, 29, 30, 34, 35, 36, 37, 40, 41, 43, 44, 46, 47, 49, 50, 51, 53, 54, 56, 59, 61, 62, 64, 65, 70, 72, 76, 78, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
