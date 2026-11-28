# KL8 NeuralForecast Predictions — 2026-11-29

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2139 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 07 | 09 | 14 | 15 | 19 | 20 | 21 | 32 | 34 | 44 | 46 | 49 | 50 | 55 | 56 | 65 | 66 | 71 | 76 |
| **PatchTST_Bernoulli** | 01 | 02 | 09 | 14 | 22 | 24 | 27 | 32 | 35 | 44 | 47 | 49 | 53 | 54 | 60 | 64 | 67 | 69 | 75 | 79 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 09, 14, 32, 44, 49
- **≥1/2 models**: (35 numbers) 01, 02, 06, 07, 09, 14, 15, 19, 20, 21, 22, 24, 27, 32, 34, 35, 44, 46, 47, 49, 50, 53, 54, 55, 56, 60, 64, 65, 66, 67, 69, 71, 75, 76, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
