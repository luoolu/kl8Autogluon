# KL8 NeuralForecast Predictions — 2026-12-21

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2161 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 07 | 12 | 17 | 20 | 25 | 28 | 31 | 33 | 37 | 39 | 40 | 47 | 52 | 54 | 57 | 62 | 63 | 73 | 80 |
| **PatchTST_Bernoulli** | 13 | 21 | 30 | 34 | 36 | 37 | 38 | 39 | 40 | 45 | 48 | 60 | 61 | 64 | 65 | 66 | 67 | 69 | 73 | 79 |


## Cross-model consensus

- **≥2/2 models**: (4 numbers) 37, 39, 40, 73
- **≥1/2 models**: (36 numbers) 04, 07, 12, 13, 17, 20, 21, 25, 28, 30, 31, 33, 34, 36, 37, 38, 39, 40, 45, 47, 48, 52, 54, 57, 60, 61, 62, 63, 64, 65, 66, 67, 69, 73, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
