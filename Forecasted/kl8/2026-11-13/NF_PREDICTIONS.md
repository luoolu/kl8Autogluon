# KL8 NeuralForecast Predictions — 2026-11-13

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2123 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 08 | 12 | 13 | 17 | 20 | 23 | 28 | 30 | 31 | 33 | 35 | 42 | 45 | 46 | 47 | 48 | 49 | 63 | 72 | 79 |
| **PatchTST_Bernoulli** | 02 | 05 | 09 | 10 | 19 | 20 | 21 | 30 | 38 | 42 | 46 | 55 | 57 | 64 | 65 | 72 | 73 | 75 | 77 | 80 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 20, 30, 42, 46, 72
- **≥1/2 models**: (35 numbers) 02, 05, 08, 09, 10, 12, 13, 17, 19, 20, 21, 23, 28, 30, 31, 33, 35, 38, 42, 45, 46, 47, 48, 49, 55, 57, 63, 64, 65, 72, 73, 75, 77, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
