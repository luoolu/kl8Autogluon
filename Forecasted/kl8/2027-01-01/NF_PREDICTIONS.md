# KL8 NeuralForecast Predictions — 2027-01-01

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2172 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 15 | 23 | 29 | 30 | 31 | 33 | 34 | 35 | 36 | 45 | 46 | 48 | 52 | 59 | 64 | 65 | 68 | 69 | 70 | 74 |
| **PatchTST_Bernoulli** | 01 | 03 | 08 | 12 | 14 | 15 | 20 | 34 | 40 | 41 | 49 | 50 | 51 | 59 | 60 | 64 | 66 | 68 | 78 | 80 |


## Cross-model consensus

- **≥2/2 models**: (5 numbers) 15, 34, 59, 64, 68
- **≥1/2 models**: (35 numbers) 01, 03, 08, 12, 14, 15, 20, 23, 29, 30, 31, 33, 34, 35, 36, 40, 41, 45, 46, 48, 49, 50, 51, 52, 59, 60, 64, 65, 66, 68, 69, 70, 74, 78, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
