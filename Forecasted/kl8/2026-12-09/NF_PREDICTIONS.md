# KL8 NeuralForecast Predictions — 2026-12-09

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2149 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 09 | 14 | 15 | 16 | 17 | 25 | 30 | 33 | 35 | 36 | 40 | 41 | 56 | 57 | 59 | 62 | 63 | 64 | 69 |
| **PatchTST_Bernoulli** | 01 | 02 | 03 | 04 | 05 | 11 | 22 | 24 | 28 | 31 | 33 | 40 | 42 | 46 | 47 | 48 | 51 | 53 | 64 | 67 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 33, 40, 64
- **≥1/2 models**: (37 numbers) 01, 02, 03, 04, 05, 06, 09, 11, 14, 15, 16, 17, 22, 24, 25, 28, 30, 31, 33, 35, 36, 40, 41, 42, 46, 47, 48, 51, 53, 56, 57, 59, 62, 63, 64, 67, 69


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
