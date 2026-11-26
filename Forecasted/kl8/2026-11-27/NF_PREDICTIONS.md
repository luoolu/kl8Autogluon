# KL8 NeuralForecast Predictions — 2026-11-27

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2137 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 09 | 15 | 16 | 17 | 19 | 20 | 21 | 25 | 32 | 40 | 46 | 55 | 56 | 62 | 64 | 65 | 66 | 71 | 77 |
| **PatchTST_Bernoulli** | 02 | 03 | 12 | 13 | 19 | 22 | 23 | 24 | 31 | 32 | 33 | 34 | 39 | 47 | 51 | 55 | 57 | 60 | 65 | 69 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 19, 32, 55, 65
- **≥1/2 models**: (36 numbers) 02, 03, 06, 09, 12, 13, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 31, 32, 33, 34, 39, 40, 46, 47, 51, 55, 56, 57, 60, 62, 64, 65, 66, 69, 71, 77


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
