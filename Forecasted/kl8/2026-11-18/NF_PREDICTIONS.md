# KL8 NeuralForecast Predictions — 2026-11-18

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2128 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 08 | 09 | 14 | 15 | 18 | 28 | 35 | 37 | 38 | 48 | 52 | 53 | 59 | 62 | 63 | 65 | 69 | 78 | 80 |
| **PatchTST_Bernoulli** | 03 | 09 | 18 | 25 | 26 | 32 | 38 | 40 | 50 | 55 | 59 | 61 | 64 | 65 | 67 | 68 | 77 | 78 | 79 | 80 |


## Cross-model consensus

- **≥2/2 models**: (7 numbers) 09, 18, 38, 59, 65, 78, 80
- **≥1/2 models**: (33 numbers) 01, 03, 08, 09, 14, 15, 18, 25, 26, 28, 32, 35, 37, 38, 40, 48, 50, 52, 53, 55, 59, 61, 62, 63, 64, 65, 67, 68, 69, 77, 78, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
