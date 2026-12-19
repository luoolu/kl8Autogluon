# KL8 NeuralForecast Predictions — 2026-12-20

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2160 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 05 | 09 | 12 | 17 | 20 | 25 | 31 | 33 | 34 | 37 | 38 | 39 | 40 | 52 | 57 | 63 | 64 | 73 | 80 |
| **PatchTST_Bernoulli** | 03 | 06 | 11 | 21 | 31 | 34 | 36 | 42 | 43 | 46 | 50 | 51 | 57 | 60 | 65 | 66 | 68 | 69 | 71 | 79 |


## Cross-model consensus

- **≥2/2 models**: (3 numbers) 31, 34, 57
- **≥1/2 models**: (37 numbers) 03, 04, 05, 06, 09, 11, 12, 17, 20, 21, 25, 31, 33, 34, 36, 37, 38, 39, 40, 42, 43, 46, 50, 51, 52, 57, 60, 63, 64, 65, 66, 68, 69, 71, 73, 79, 80


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
