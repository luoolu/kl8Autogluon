# KL8 NeuralForecast Predictions — 2026-11-11

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2121 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 13 | 20 | 21 | 23 | 25 | 28 | 35 | 36 | 38 | 42 | 43 | 45 | 46 | 48 | 49 | 57 | 72 | 77 | 79 |
| **PatchTST_Bernoulli** | 08 | 12 | 20 | 23 | 26 | 28 | 31 | 37 | 41 | 43 | 46 | 50 | 53 | 59 | 60 | 62 | 65 | 70 | 71 | 75 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 20, 23, 28, 43, 46
- **≥1/2 models**: (35 numbers) 02, 08, 12, 13, 20, 21, 23, 25, 26, 28, 31, 35, 36, 37, 38, 41, 42, 43, 45, 46, 48, 49, 50, 53, 57, 59, 60, 62, 65, 70, 71, 72, 75, 77, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
