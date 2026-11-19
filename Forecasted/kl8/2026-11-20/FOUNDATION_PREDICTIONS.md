# KL8 TimesFM 3.0 Predictions — 2026-11-20

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2130 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 08 | 09 | 11 | 12 | 17 | 25 | 27 | 33 | 35 | 44 | 48 | 57 | 58 | 62 | 63 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 07 | 09 | 11 | 12 | 14 | 19 | 25 | 27 | 28 | 35 | 44 | 57 | 58 | 62 | 63 | 66 | 69 | 73 | 75 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 03 | 07 | 11 | 23 | 27 | 28 | 30 | 33 | 41 | 45 | 47 | 53 | 56 | 58 | 68 | 73 | 76 | 79 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 07 | 11 | 14 | 15 | 23 | 27 | 28 | 33 | 41 | 45 | 47 | 56 | 58 | 66 | 73 | 76 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.27e-04 | non-degenerate |
| `TimesFM3_ft` | 8.56e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.96e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.89e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 07, 11, 27, 58, 73
- **≥3/4 models**: (8 numbers) 02, 07, 11, 27, 28, 33, 58, 73
- **≥2/4 models**: (28 numbers) 01, 02, 03, 07, 09, 11, 12, 14, 23, 25, 27, 28, 33, 35, 41, 44, 45, 47, 56, 57, 58, 62, 63, 66, 73, 75, 76, 79


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
