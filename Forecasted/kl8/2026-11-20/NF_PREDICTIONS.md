# KL8 NeuralForecast Predictions — 2026-11-20

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2130 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 09 | 14 | 15 | 18 | 28 | 35 | 37 | 38 | 46 | 48 | 53 | 57 | 59 | 63 | 65 | 70 | 77 | 78 | 80 |
| **PatchTST_Bernoulli** | 03 | 06 | 07 | 10 | 19 | 22 | 23 | 27 | 32 | 33 | 34 | 37 | 40 | 52 | 54 | 55 | 60 | 62 | 65 | 69 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 37, 65
- **≥1/2 models**: (38 numbers) 03, 06, 07, 08, 09, 10, 14, 15, 18, 19, 22, 23, 27, 28, 32, 33, 34, 35, 37, 38, 40, 46, 48, 52, 53, 54, 55, 57, 59, 60, 62, 63, 65, 69, 70, 77, 78, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
