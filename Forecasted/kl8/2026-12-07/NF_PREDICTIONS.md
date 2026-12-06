# KL8 NeuralForecast Predictions — 2026-12-07

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2147 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 08 | 10 | 11 | 13 | 23 | 24 | 26 | 32 | 38 | 40 | 42 | 44 | 45 | 46 | 48 | 51 | 67 | 76 | 79 |
| **PatchTST_Bernoulli** | 18 | 20 | 21 | 26 | 31 | 33 | 34 | 41 | 42 | 43 | 46 | 49 | 51 | 52 | 54 | 62 | 64 | 65 | 66 | 79 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 26, 42, 46, 51, 79
- **≥1/2 models**: (35 numbers) 02, 08, 10, 11, 13, 18, 20, 21, 23, 24, 26, 31, 32, 33, 34, 38, 40, 41, 42, 43, 44, 45, 46, 48, 49, 51, 52, 54, 62, 64, 65, 66, 67, 76, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
