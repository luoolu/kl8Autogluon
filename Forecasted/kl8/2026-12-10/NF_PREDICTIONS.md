# KL8 NeuralForecast Predictions — 2026-12-10

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2150 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 10 | 19 | 23 | 24 | 27 | 29 | 38 | 39 | 49 | 57 | 58 | 60 | 70 | 72 | 73 | 75 | 76 |
| **PatchTST_Bernoulli** | 03 | 12 | 15 | 18 | 25 | 27 | 30 | 37 | 39 | 40 | 48 | 52 | 55 | 57 | 61 | 69 | 71 | 75 | 78 | 79 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 27, 39, 57, 75
- **≥1/2 models**: (36 numbers) 01, 02, 03, 04, 10, 12, 15, 18, 19, 23, 24, 25, 27, 29, 30, 37, 38, 39, 40, 48, 49, 52, 55, 57, 58, 60, 61, 69, 70, 71, 72, 73, 75, 76, 78, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
