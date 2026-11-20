# KL8 NeuralForecast Predictions — 2026-11-21

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2131 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 09 | 12 | 15 | 17 | 18 | 20 | 21 | 31 | 35 | 37 | 39 | 41 | 53 | 57 | 59 | 62 | 64 | 77 | 78 | 80 |
| **PatchTST_Bernoulli** | 01 | 07 | 10 | 24 | 32 | 33 | 38 | 45 | 55 | 60 | 61 | 63 | 65 | 67 | 68 | 69 | 73 | 76 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 78, 80
- **≥1/2 models**: (38 numbers) 01, 07, 09, 10, 12, 15, 17, 18, 20, 21, 24, 31, 32, 33, 35, 37, 38, 39, 41, 45, 53, 55, 57, 59, 60, 61, 62, 63, 64, 65, 67, 68, 69, 73, 76, 77, 78, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
