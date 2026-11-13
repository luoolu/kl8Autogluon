# KL8 NeuralForecast Predictions — 2026-11-14

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2124 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 13 | 17 | 20 | 23 | 28 | 30 | 33 | 35 | 36 | 42 | 45 | 46 | 47 | 48 | 49 | 51 | 63 | 69 | 79 |
| **PatchTST_Bernoulli** | 04 | 07 | 08 | 13 | 15 | 19 | 20 | 21 | 24 | 30 | 49 | 55 | 57 | 60 | 65 | 66 | 70 | 72 | 75 | 77 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 08, 13, 20, 30, 49
- **≥1/2 models**: (35 numbers) 04, 07, 08, 13, 15, 17, 19, 20, 21, 23, 24, 28, 30, 33, 35, 36, 42, 45, 46, 47, 48, 49, 51, 55, 57, 60, 63, 65, 66, 69, 70, 72, 75, 77, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
