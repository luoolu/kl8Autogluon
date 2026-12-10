# KL8 NeuralForecast Predictions — 2026-12-11

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2151 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 03 | 04 | 08 | 10 | 11 | 13 | 23 | 24 | 29 | 38 | 39 | 45 | 48 | 57 | 58 | 67 | 72 | 73 | 76 | 78 |
| **PatchTST_Bernoulli** | 03 | 04 | 08 | 09 | 24 | 28 | 31 | 33 | 41 | 47 | 48 | 50 | 52 | 63 | 64 | 65 | 67 | 68 | 69 | 77 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 03, 04, 08, 24, 48, 67
- **≥1/2 models**: (34 numbers) 03, 04, 08, 09, 10, 11, 13, 23, 24, 28, 29, 31, 33, 38, 39, 41, 45, 47, 48, 50, 52, 57, 58, 63, 64, 65, 67, 68, 69, 72, 73, 76, 77, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
