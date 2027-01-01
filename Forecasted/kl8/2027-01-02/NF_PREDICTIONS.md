# KL8 NeuralForecast Predictions — 2027-01-02

Models: NeuralForecast — DeepAR / PatchTST, Bernoulli likelihood

Training rows used: 2173 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with integer `freq=1`


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **DeepAR_Bernoulli** | 04 | 07 | 09 | 10 | 17 | 24 | 25 | 27 | 33 | 38 | 39 | 42 | 51 | 53 | 57 | 63 | 66 | 67 | 75 | 78 |
| **PatchTST_Bernoulli** | 01 | 04 | 15 | 16 | 19 | 21 | 23 | 29 | 31 | 33 | 35 | 42 | 43 | 45 | 50 | 62 | 65 | 66 | 75 | 78 |


## Cross-model consensus

- **≥2/2 models**: (6 numbers) 04, 33, 42, 66, 75, 78
- **≥1/2 models**: (34 numbers) 01, 04, 07, 09, 10, 15, 16, 17, 19, 21, 23, 24, 25, 27, 29, 31, 33, 35, 38, 39, 42, 43, 45, 50, 51, 53, 57, 62, 63, 65, 66, 67, 75, 78


> **Tracked for the record — no evidence of signal.** The scored daily record of these NeuralForecast streams and the E153 PatchTST replay (after the E152 usage audit) found no information beyond chance; their pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
