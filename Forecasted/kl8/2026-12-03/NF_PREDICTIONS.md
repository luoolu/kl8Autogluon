# KL8 NeuralForecast Predictions — 2026-12-03

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2143 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 05 | 06 | 07 | 08 | 13 | 14 | 21 | 22 | 30 | 32 | 40 | 42 | 44 | 45 | 46 | 51 | 55 | 56 | 77 | 78 |
| **PatchTST_Bernoulli** | 04 | 10 | 22 | 24 | 31 | 32 | 34 | 37 | 39 | 45 | 47 | 49 | 52 | 53 | 56 | 57 | 62 | 63 | 69 | 75 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 22, 32, 45, 56
- **≥1/2 models**: (36 numbers) 04, 05, 06, 07, 08, 10, 13, 14, 21, 22, 24, 30, 31, 32, 34, 37, 39, 40, 42, 44, 45, 46, 47, 49, 51, 52, 53, 55, 56, 57, 62, 63, 69, 75, 77, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
