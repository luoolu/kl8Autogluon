# KL8 NeuralForecast Predictions — 2026-12-12

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2152 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 22 | 23 | 27 | 29 | 38 | 39 | 41 | 42 | 49 | 57 | 58 | 59 | 72 | 73 | 74 | 75 | 76 |
| **PatchTST_Bernoulli** | 04 | 14 | 17 | 25 | 26 | 29 | 30 | 33 | 37 | 41 | 42 | 54 | 60 | 61 | 62 | 71 | 72 | 76 | 78 | 79 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 04, 29, 41, 42, 72, 76
- **≥1/2 models**: (34 numbers) 01, 02, 04, 14, 17, 22, 23, 25, 26, 27, 29, 30, 33, 37, 38, 39, 41, 42, 49, 54, 57, 58, 59, 60, 61, 62, 71, 72, 73, 74, 75, 76, 78, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
