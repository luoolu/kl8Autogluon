# KL8 NeuralForecast Predictions — 2026-12-13

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2153 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 09 | 19 | 22 | 23 | 27 | 29 | 39 | 41 | 42 | 57 | 58 | 59 | 70 | 72 | 74 | 75 | 76 |
| **PatchTST_Bernoulli** | 01 | 12 | 18 | 22 | 25 | 27 | 29 | 33 | 38 | 40 | 41 | 42 | 51 | 52 | 54 | 58 | 64 | 68 | 70 | 75 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 01, 22, 27, 29, 41, 42, 58, 70, 75
- **≥1/2 models**: (31 numbers) 01, 02, 04, 09, 12, 18, 19, 22, 23, 25, 27, 29, 33, 38, 39, 40, 41, 42, 51, 52, 54, 57, 58, 59, 64, 68, 70, 72, 74, 75, 76


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
