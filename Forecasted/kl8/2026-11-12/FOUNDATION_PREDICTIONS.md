# KL8 TimesFM 3.0 Predictions — 2026-11-12

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2122 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 08 | 09 | 11 | 12 | 17 | 23 | 25 | 27 | 33 | 35 | 43 | 50 | 51 | 62 | 63 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 05 | 07 | 08 | 10 | 11 | 12 | 17 | 23 | 25 | 26 | 27 | 33 | 35 | 45 | 51 | 53 | 63 | 72 | 73 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 07 | 09 | 11 | 12 | 16 | 18 | 19 | 27 | 30 | 32 | 38 | 39 | 43 | 44 | 56 | 60 | 62 | 73 |
| **TimesFM3_mv_ft** | 01 | 02 | 07 | 11 | 16 | 18 | 19 | 27 | 30 | 32 | 38 | 39 | 43 | 44 | 51 | 56 | 60 | 62 | 73 | 76 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.47e-04 | non-degenerate |
| `TimesFM3_ft` | 1.48e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.39e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.16e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 02, 07, 11, 27, 73
- **≥3/4 models**: (9 numbers) 02, 07, 11, 12, 27, 43, 51, 62, 73
- **≥2/4 models**: (29 numbers) 01, 02, 07, 08, 09, 11, 12, 16, 17, 18, 19, 23, 25, 27, 30, 32, 33, 35, 38, 39, 43, 44, 51, 56, 60, 62, 63, 72, 73


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
