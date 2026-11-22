# KL8 TimesFM 3.0 Predictions — 2026-11-23

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2133 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 17 | 25 | 26 | 27 | 33 | 35 | 37 | 43 | 44 | 47 | 51 | 53 | 58 | 62 | 72 | 73 |
| **TimesFM3_ft** | 02 | 09 | 16 | 17 | 19 | 25 | 26 | 27 | 33 | 35 | 37 | 47 | 50 | 51 | 52 | 58 | 62 | 73 | 74 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 09 | 11 | 17 | 19 | 23 | 25 | 27 | 33 | 34 | 35 | 40 | 47 | 50 | 52 | 53 | 58 | 73 | 75 |
| **TimesFM3_mv_ft** | 01 | 02 | 05 | 09 | 17 | 23 | 25 | 27 | 33 | 34 | 37 | 40 | 47 | 50 | 51 | 52 | 53 | 58 | 73 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.92e-04 | non-degenerate |
| `TimesFM3_ft` | 1.56e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.31e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.63e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (9 numbers) 02, 09, 17, 25, 27, 33, 47, 58, 73
- **≥3/4 models**: (15 numbers) 02, 09, 17, 25, 27, 33, 35, 37, 47, 50, 51, 52, 53, 58, 73
- **≥2/4 models**: (24 numbers) 02, 05, 09, 11, 17, 19, 23, 25, 26, 27, 33, 34, 35, 37, 40, 47, 50, 51, 52, 53, 58, 62, 73, 75


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
