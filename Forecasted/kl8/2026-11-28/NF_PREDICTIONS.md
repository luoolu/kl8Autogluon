# KL8 NeuralForecast Predictions — 2026-11-28

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2138 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 09 | 15 | 17 | 19 | 20 | 21 | 25 | 30 | 32 | 40 | 56 | 57 | 59 | 62 | 64 | 67 | 71 | 74 | 77 |
| **PatchTST_Bernoulli** | 02 | 06 | 07 | 13 | 20 | 22 | 26 | 30 | 32 | 33 | 37 | 39 | 43 | 46 | 47 | 51 | 52 | 60 | 67 | 79 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 06, 20, 30, 32, 67
- **≥1/2 models**: (35 numbers) 02, 06, 07, 09, 13, 15, 17, 19, 20, 21, 22, 25, 26, 30, 32, 33, 37, 39, 40, 43, 46, 47, 51, 52, 56, 57, 59, 60, 62, 64, 67, 71, 74, 77, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
