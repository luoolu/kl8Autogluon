# KL8 NeuralForecast Predictions — 2026-12-02

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2142 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 01 | 02 | 18 | 27 | 28 | 29 | 33 | 37 | 39 | 41 | 47 | 48 | 52 | 54 | 57 | 58 | 63 | 64 | 67 | 75 |
| **PatchTST_Bernoulli** | 07 | 13 | 15 | 24 | 27 | 28 | 34 | 37 | 38 | 41 | 43 | 46 | 52 | 63 | 65 | 68 | 69 | 72 | 73 | 76 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 27, 28, 37, 41, 52, 63
- **≥1/2 models**: (34 numbers) 01, 02, 07, 13, 15, 18, 24, 27, 28, 29, 33, 34, 37, 38, 39, 41, 43, 46, 47, 48, 52, 54, 57, 58, 63, 64, 65, 67, 68, 69, 72, 73, 75, 76


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
