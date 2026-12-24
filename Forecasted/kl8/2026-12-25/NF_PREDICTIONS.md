# KL8 NeuralForecast Predictions — 2026-12-25

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2165 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 10 | 12 | 17 | 25 | 26 | 28 | 40 | 43 | 44 | 47 | 53 | 54 | 61 | 62 | 64 | 65 | 72 | 78 | 80 |
| **PatchTST_Bernoulli** | 01 | 05 | 14 | 17 | 18 | 20 | 21 | 25 | 33 | 36 | 37 | 39 | 40 | 43 | 45 | 46 | 51 | 58 | 60 | 75 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 17, 25, 40, 43
- **≥1/2 models**: (36 numbers) 01, 05, 08, 10, 12, 14, 17, 18, 20, 21, 25, 26, 28, 33, 36, 37, 39, 40, 43, 44, 45, 46, 47, 51, 53, 54, 58, 60, 61, 62, 64, 65, 72, 75, 78, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
