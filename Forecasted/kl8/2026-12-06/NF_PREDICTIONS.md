# KL8 NeuralForecast Predictions — 2026-12-06

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2146 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 03 | 04 | 08 | 10 | 11 | 13 | 21 | 23 | 24 | 32 | 38 | 42 | 45 | 46 | 48 | 51 | 67 | 76 | 79 |
| **PatchTST_Bernoulli** | 02 | 08 | 10 | 11 | 12 | 13 | 18 | 33 | 34 | 37 | 39 | 41 | 45 | 54 | 55 | 65 | 68 | 70 | 76 | 80 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 02, 08, 10, 11, 13, 45, 76
- **≥1/2 models**: (33 numbers) 02, 03, 04, 08, 10, 11, 12, 13, 18, 21, 23, 24, 32, 33, 34, 37, 38, 39, 41, 42, 45, 46, 48, 51, 54, 55, 65, 67, 68, 70, 76, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
