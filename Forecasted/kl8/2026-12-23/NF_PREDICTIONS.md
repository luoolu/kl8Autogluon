# KL8 NeuralForecast Predictions — 2026-12-23

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2163 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 12 | 17 | 24 | 25 | 37 | 40 | 44 | 47 | 48 | 52 | 54 | 56 | 57 | 63 | 69 | 71 | 73 | 76 | 80 |
| **PatchTST_Bernoulli** | 03 | 07 | 08 | 11 | 13 | 15 | 17 | 31 | 38 | 45 | 52 | 62 | 65 | 66 | 68 | 70 | 71 | 76 | 78 | 79 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 07, 17, 52, 71, 76
- **≥1/2 models**: (35 numbers) 03, 07, 08, 11, 12, 13, 15, 17, 24, 25, 31, 37, 38, 40, 44, 45, 47, 48, 52, 54, 56, 57, 62, 63, 65, 66, 68, 69, 70, 71, 73, 76, 78, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
