# KL8 NeuralForecast Predictions — 2026-12-27

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2167 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 02 | 07 | 12 | 15 | 17 | 21 | 22 | 25 | 28 | 29 | 33 | 36 | 49 | 52 | 54 | 56 | 57 | 70 | 73 | 77 |
| **PatchTST_Bernoulli** | 02 | 07 | 09 | 16 | 18 | 20 | 21 | 25 | 28 | 32 | 41 | 46 | 48 | 54 | 62 | 67 | 70 | 73 | 77 | 79 |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 02, 07, 21, 25, 28, 54, 70, 73, 77
- **≥1/2 models**: (31 numbers) 02, 07, 09, 12, 15, 16, 17, 18, 20, 21, 22, 25, 28, 29, 32, 33, 36, 41, 46, 48, 49, 52, 54, 56, 57, 62, 67, 70, 73, 77, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
