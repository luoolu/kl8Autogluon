# KL8 TimesFM 3.0 Predictions — 2026-11-24

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2134 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 16 | 17 | 25 | 27 | 33 | 35 | 37 | 44 | 51 | 53 | 57 | 58 | 62 | 72 | 73 | 77 |
| **TimesFM3_ft** | 01 | 02 | 09 | 16 | 17 | 19 | 25 | 35 | 37 | 44 | 47 | 51 | 53 | 58 | 62 | 66 | 72 | 73 | 74 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 05 | 07 | 13 | 16 | 21 | 23 | 33 | 34 | 41 | 44 | 45 | 47 | 57 | 59 | 63 | 73 | 74 | 80 |
| **TimesFM3_mv_ft** | 01 | 05 | 07 | 13 | 16 | 17 | 21 | 23 | 33 | 34 | 41 | 44 | 45 | 47 | 56 | 59 | 63 | 73 | 74 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.22e-04 | non-degenerate |
| `TimesFM3_ft` | 1.30e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.24e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.48e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 16, 44, 73
- **≥3/4 models**: (10 numbers) 01, 02, 07, 16, 17, 33, 44, 47, 73, 74
- **≥2/4 models**: (31 numbers) 01, 02, 05, 07, 09, 13, 16, 17, 21, 23, 25, 33, 34, 35, 37, 41, 44, 45, 47, 51, 53, 57, 58, 59, 62, 63, 72, 73, 74, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
