# KL8 NeuralForecast Predictions — 2026-12-22

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2162 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 07 | 12 | 17 | 24 | 25 | 28 | 33 | 37 | 39 | 40 | 44 | 47 | 48 | 52 | 54 | 56 | 57 | 63 | 73 | 80 |
| **PatchTST_Bernoulli** | 01 | 10 | 17 | 18 | 26 | 30 | 31 | 33 | 40 | 41 | 44 | 47 | 57 | 61 | 62 | 64 | 65 | 72 | 74 | 79 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 17, 33, 40, 44, 47, 57
- **≥1/2 models**: (34 numbers) 01, 07, 10, 12, 17, 18, 24, 25, 26, 28, 30, 31, 33, 37, 39, 40, 41, 44, 47, 48, 52, 54, 56, 57, 61, 62, 63, 64, 65, 72, 73, 74, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
