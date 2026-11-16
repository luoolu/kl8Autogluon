# KL8 NeuralForecast Predictions — 2026-11-17

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2127 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 13 | 14 | 23 | 29 | 33 | 35 | 38 | 47 | 48 | 51 | 53 | 58 | 61 | 67 | 68 | 69 | 70 | 75 | 79 |
| **PatchTST_Bernoulli** | 03 | 04 | 06 | 09 | 20 | 21 | 27 | 29 | 32 | 33 | 40 | 46 | 48 | 55 | 63 | 64 | 65 | 70 | 72 | 78 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 29, 33, 48, 70
- **≥1/2 models**: (36 numbers) 03, 04, 06, 08, 09, 13, 14, 20, 21, 23, 27, 29, 32, 33, 35, 38, 40, 46, 47, 48, 51, 53, 55, 58, 61, 63, 64, 65, 67, 68, 69, 70, 72, 75, 78, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
