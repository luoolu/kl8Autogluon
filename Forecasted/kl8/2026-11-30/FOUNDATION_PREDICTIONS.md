# KL8 TimesFM 3.0 Predictions — 2026-11-30

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2140 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 12 | 14 | 16 | 17 | 25 | 27 | 35 | 44 | 53 | 56 | 62 | 63 | 69 | 71 | 72 | 73 |
| **TimesFM3_ft** | 02 | 09 | 11 | 12 | 14 | 15 | 16 | 17 | 25 | 27 | 35 | 44 | 51 | 53 | 62 | 66 | 71 | 73 | 75 | 78 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 11 | 12 | 14 | 18 | 25 | 27 | 28 | 35 | 37 | 44 | 49 | 50 | 53 | 56 | 57 | 68 | 73 | 75 |
| **TimesFM3_mv_ft** | 02 | 05 | 11 | 12 | 14 | 18 | 19 | 25 | 27 | 28 | 35 | 37 | 44 | 49 | 53 | 57 | 68 | 69 | 73 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.93e-04 | non-degenerate |
| `TimesFM3_ft` | 1.17e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.98e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.91e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (10 numbers) 02, 11, 12, 14, 25, 27, 35, 44, 53, 73
- **≥3/4 models**: (11 numbers) 02, 11, 12, 14, 25, 27, 35, 44, 53, 73, 75
- **≥2/4 models**: (25 numbers) 02, 05, 09, 11, 12, 14, 16, 17, 18, 25, 27, 28, 35, 37, 44, 49, 53, 56, 57, 62, 68, 69, 71, 73, 75


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
