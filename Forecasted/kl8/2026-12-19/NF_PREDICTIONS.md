# KL8 NeuralForecast Predictions — 2026-12-19

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2159 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 03 | 08 | 10 | 11 | 14 | 18 | 21 | 23 | 26 | 30 | 44 | 46 | 53 | 54 | 62 | 70 | 72 | 77 | 78 |
| **PatchTST_Bernoulli** | 03 | 09 | 15 | 17 | 18 | 20 | 25 | 39 | 43 | 44 | 47 | 49 | 51 | 54 | 62 | 64 | 65 | 68 | 71 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 03, 18, 44, 54, 62, 78
- **≥1/2 models**: (34 numbers) 01, 03, 08, 09, 10, 11, 14, 15, 17, 18, 20, 21, 23, 25, 26, 30, 39, 43, 44, 46, 47, 49, 51, 53, 54, 62, 64, 65, 68, 70, 71, 72, 77, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
