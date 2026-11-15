# KL8 TimesFM 3.0 Predictions — 2026-11-16

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2126 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 13 | 17 | 27 | 33 | 35 | 45 | 48 | 53 | 58 | 61 | 62 | 66 | 68 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 08 | 11 | 13 | 14 | 27 | 34 | 35 | 44 | 45 | 47 | 48 | 50 | 56 | 58 | 66 | 69 | 73 | 75 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 08 | 11 | 12 | 13 | 22 | 27 | 32 | 33 | 34 | 35 | 37 | 39 | 56 | 63 | 66 | 68 | 69 | 73 | 74 |
| **TimesFM3_mv_ft** | 05 | 11 | 13 | 14 | 22 | 25 | 27 | 32 | 33 | 34 | 35 | 39 | 56 | 60 | 63 | 66 | 68 | 69 | 73 | 74 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.99e-04 | non-degenerate |
| `TimesFM3_ft` | 6.87e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.96e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.73e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 11, 13, 27, 35, 66, 73
- **≥3/4 models**: (12 numbers) 02, 11, 13, 27, 33, 34, 35, 56, 66, 68, 69, 73
- **≥2/4 models**: (23 numbers) 02, 08, 11, 13, 14, 22, 27, 32, 33, 34, 35, 39, 45, 48, 56, 58, 63, 66, 68, 69, 73, 74, 75


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
