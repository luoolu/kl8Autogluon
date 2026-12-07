# KL8 NeuralForecast Predictions — 2026-12-08

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2148 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 08 | 10 | 11 | 13 | 22 | 23 | 24 | 32 | 38 | 42 | 45 | 46 | 48 | 51 | 67 | 76 | 79 |
| **PatchTST_Bernoulli** | 01 | 06 | 11 | 14 | 17 | 18 | 22 | 23 | 30 | 33 | 36 | 40 | 41 | 42 | 43 | 47 | 51 | 61 | 62 | 64 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 01, 11, 22, 23, 42, 51
- **≥1/2 models**: (34 numbers) 01, 02, 04, 06, 08, 10, 11, 13, 14, 17, 18, 22, 23, 24, 30, 32, 33, 36, 38, 40, 41, 42, 43, 45, 46, 47, 48, 51, 61, 62, 64, 67, 76, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
