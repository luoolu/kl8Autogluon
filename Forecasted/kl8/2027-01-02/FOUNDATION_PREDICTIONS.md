# KL8 TimesFM 3.0 Predictions — 2027-01-02

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2173 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: trained `lora_2027001` on 2173 draws



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 05 | 09 | 10 | 11 | 12 | 17 | 19 | 26 | 27 | 35 | 44 | 48 | 56 | 57 | 65 | 73 | 76 | 80 |
| **TimesFM3_ft** | 02 | 09 | 10 | 11 | 12 | 14 | 16 | 17 | 19 | 21 | 26 | 33 | 35 | 37 | 53 | 56 | 65 | 72 | 73 | 76 |
| **TimesFM3_mv_zeroshot** | 09 | 10 | 11 | 12 | 17 | 19 | 23 | 27 | 33 | 35 | 36 | 44 | 48 | 50 | 54 | 58 | 65 | 68 | 73 | 80 |
| **TimesFM3_mv_ft** | 09 | 10 | 11 | 12 | 17 | 19 | 23 | 36 | 38 | 44 | 48 | 50 | 52 | 53 | 54 | 58 | 65 | 68 | 73 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.19e-04 | non-degenerate |
| `TimesFM3_ft` | 5.35e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.65e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.35e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (8 numbers) 09, 10, 11, 12, 17, 19, 65, 73
- **≥3/4 models**: (12 numbers) 09, 10, 11, 12, 17, 19, 35, 44, 48, 65, 73, 80
- **≥2/4 models**: (25 numbers) 02, 09, 10, 11, 12, 17, 19, 23, 26, 27, 33, 35, 36, 44, 48, 50, 53, 54, 56, 58, 65, 68, 73, 76, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
