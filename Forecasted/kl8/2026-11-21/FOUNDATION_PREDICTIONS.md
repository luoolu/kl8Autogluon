# KL8 TimesFM 3.0 Predictions — 2026-11-21

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2131 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 12 | 17 | 25 | 26 | 27 | 35 | 41 | 44 | 53 | 58 | 61 | 62 | 72 | 73 | 75 | 77 |
| **TimesFM3_ft** | 02 | 07 | 09 | 11 | 17 | 25 | 26 | 27 | 34 | 35 | 39 | 44 | 45 | 49 | 51 | 53 | 61 | 72 | 73 | 75 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 08 | 10 | 12 | 23 | 27 | 30 | 33 | 34 | 35 | 39 | 47 | 51 | 53 | 56 | 61 | 72 | 73 | 79 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 05 | 07 | 08 | 23 | 27 | 30 | 34 | 35 | 39 | 47 | 51 | 53 | 56 | 61 | 72 | 73 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.38e-04 | non-degenerate |
| `TimesFM3_ft` | 8.53e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.63e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 4.16e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (8 numbers) 02, 07, 27, 35, 53, 61, 72, 73
- **≥3/4 models**: (11 numbers) 02, 07, 27, 34, 35, 39, 51, 53, 61, 72, 73
- **≥2/4 models**: (25 numbers) 02, 07, 08, 09, 11, 12, 17, 23, 25, 26, 27, 30, 34, 35, 39, 44, 47, 51, 53, 56, 61, 72, 73, 75, 79


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
