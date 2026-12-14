# KL8 NeuralForecast Predictions — 2026-12-15

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2155 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 04 | 19 | 22 | 27 | 29 | 36 | 37 | 39 | 41 | 42 | 52 | 57 | 59 | 60 | 63 | 67 | 73 | 75 |
| **PatchTST_Bernoulli** | 02 | 03 | 04 | 10 | 11 | 13 | 15 | 24 | 28 | 31 | 43 | 49 | 52 | 62 | 66 | 67 | 68 | 70 | 72 | 78 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 02, 04, 52, 67
- **≥1/2 models**: (36 numbers) 01, 02, 03, 04, 10, 11, 13, 15, 19, 22, 24, 27, 28, 29, 31, 36, 37, 39, 41, 42, 43, 49, 52, 57, 59, 60, 62, 63, 66, 67, 68, 70, 72, 73, 75, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
