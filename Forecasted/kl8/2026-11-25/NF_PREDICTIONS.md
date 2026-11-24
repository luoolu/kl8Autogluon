# KL8 NeuralForecast Predictions — 2026-11-25

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2135 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 06 | 09 | 15 | 17 | 18 | 19 | 20 | 25 | 28 | 31 | 35 | 37 | 40 | 53 | 54 | 57 | 59 | 62 | 64 | 77 |
| **PatchTST_Bernoulli** | 02 | 03 | 06 | 07 | 10 | 11 | 13 | 22 | 24 | 26 | 27 | 32 | 41 | 44 | 46 | 47 | 62 | 73 | 76 | 78 |


## Cross-model consensus

- **≥2/2 models**: (2 numbers) 06, 62
- **≥1/2 models**: (38 numbers) 02, 03, 06, 07, 09, 10, 11, 13, 15, 17, 18, 19, 20, 22, 24, 25, 26, 27, 28, 31, 32, 35, 37, 40, 41, 44, 46, 47, 53, 54, 57, 59, 62, 64, 73, 76, 77, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
