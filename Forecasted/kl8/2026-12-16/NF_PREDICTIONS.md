# KL8 NeuralForecast Predictions — 2026-12-16

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2156 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 17 | 19 | 22 | 27 | 33 | 36 | 37 | 39 | 41 | 42 | 52 | 57 | 59 | 63 | 64 | 65 | 73 | 74 | 75 |
| **PatchTST_Bernoulli** | 17 | 19 | 25 | 30 | 32 | 34 | 36 | 39 | 42 | 47 | 53 | 60 | 62 | 63 | 64 | 67 | 69 | 73 | 78 | 79 |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 17, 19, 36, 39, 42, 63, 64, 73
- **≥1/2 models**: (32 numbers) 04, 17, 19, 22, 25, 27, 30, 32, 33, 34, 36, 37, 39, 41, 42, 47, 52, 53, 57, 59, 60, 62, 63, 64, 65, 67, 69, 73, 74, 75, 78, 79


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
