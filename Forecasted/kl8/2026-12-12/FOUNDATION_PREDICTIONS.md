# KL8 TimesFM 3.0 Predictions — 2026-12-12

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2152 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 09 | 11 | 14 | 17 | 23 | 25 | 27 | 32 | 33 | 35 | 44 | 51 | 53 | 56 | 58 | 62 | 73 | 75 | 77 |
| **TimesFM3_ft** | 02 | 06 | 07 | 09 | 11 | 12 | 14 | 23 | 26 | 27 | 32 | 35 | 37 | 44 | 53 | 58 | 69 | 72 | 73 | 75 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 07 | 08 | 09 | 12 | 18 | 20 | 28 | 32 | 33 | 35 | 44 | 46 | 50 | 52 | 53 | 54 | 59 | 73 |
| **TimesFM3_mv_ft** | 01 | 07 | 08 | 09 | 10 | 12 | 14 | 18 | 20 | 28 | 32 | 33 | 41 | 44 | 46 | 50 | 53 | 54 | 59 | 73 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.94e-04 | non-degenerate |
| `TimesFM3_ft` | 7.88e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.90e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.77e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 09, 32, 44, 53, 73
- **≥3/4 models**: (11 numbers) 02, 07, 09, 12, 14, 32, 33, 35, 44, 53, 73
- **≥2/4 models**: (25 numbers) 01, 02, 07, 08, 09, 11, 12, 14, 18, 20, 23, 27, 28, 32, 33, 35, 44, 46, 50, 53, 54, 58, 59, 73, 75


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
