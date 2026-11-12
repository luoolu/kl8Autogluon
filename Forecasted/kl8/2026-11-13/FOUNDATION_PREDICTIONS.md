# KL8 TimesFM 3.0 Predictions — 2026-11-13

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2123 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 11 | 12 | 17 | 23 | 25 | 27 | 33 | 35 | 43 | 47 | 50 | 51 | 63 | 66 | 69 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 07 | 17 | 19 | 23 | 27 | 33 | 35 | 37 | 45 | 47 | 50 | 54 | 60 | 63 | 66 | 69 | 72 | 73 | 75 |
| **TimesFM3_mv_zeroshot** | 02 | 10 | 15 | 17 | 19 | 22 | 27 | 30 | 32 | 39 | 41 | 49 | 50 | 51 | 68 | 72 | 73 | 75 | 76 | 80 |
| **TimesFM3_mv_ft** | 02 | 10 | 14 | 15 | 17 | 19 | 20 | 22 | 27 | 32 | 39 | 41 | 49 | 50 | 51 | 54 | 68 | 73 | 76 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.99e-04 | non-degenerate |
| `TimesFM3_ft` | 1.17e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.43e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.81e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 02, 17, 27, 50, 73
- **≥3/4 models**: (9 numbers) 02, 17, 19, 27, 50, 51, 72, 73, 75
- **≥2/4 models**: (27 numbers) 02, 07, 10, 15, 17, 19, 22, 23, 27, 32, 33, 35, 39, 41, 47, 49, 50, 51, 54, 63, 66, 68, 69, 72, 73, 75, 76


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
