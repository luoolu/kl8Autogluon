# KL8 NeuralForecast Predictions — 2026-11-26

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2136 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 09 | 17 | 18 | 19 | 21 | 24 | 25 | 28 | 31 | 33 | 35 | 36 | 40 | 41 | 48 | 54 | 57 | 59 | 62 | 64 |
| **PatchTST_Bernoulli** | 03 | 05 | 11 | 24 | 27 | 31 | 32 | 38 | 41 | 42 | 43 | 51 | 55 | 56 | 59 | 70 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 24, 31, 41, 59
- **≥1/2 models**: (36 numbers) 03, 05, 09, 11, 17, 18, 19, 21, 24, 25, 27, 28, 31, 32, 33, 35, 36, 38, 40, 41, 42, 43, 48, 51, 54, 55, 56, 57, 59, 62, 64, 70, 71, 73, 77, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
