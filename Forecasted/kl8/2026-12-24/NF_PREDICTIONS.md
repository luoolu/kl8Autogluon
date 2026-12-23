# KL8 NeuralForecast Predictions — 2026-12-24

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2164 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 12 | 14 | 17 | 25 | 26 | 28 | 40 | 43 | 44 | 47 | 48 | 52 | 54 | 57 | 63 | 64 | 69 | 72 | 76 | 80 |
| **PatchTST_Bernoulli** | 03 | 10 | 11 | 12 | 16 | 22 | 29 | 34 | 38 | 41 | 44 | 50 | 52 | 53 | 55 | 58 | 60 | 62 | 69 | 70 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 12, 44, 52, 69
- **≥1/2 models**: (36 numbers) 03, 10, 11, 12, 14, 16, 17, 22, 25, 26, 28, 29, 34, 38, 40, 41, 43, 44, 47, 48, 50, 52, 53, 54, 55, 57, 58, 60, 62, 63, 64, 69, 70, 72, 76, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
