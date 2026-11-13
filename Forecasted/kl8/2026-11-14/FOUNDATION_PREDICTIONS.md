# KL8 TimesFM 3.0 Predictions — 2026-11-14

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2124 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 11 | 12 | 25 | 27 | 28 | 33 | 35 | 43 | 44 | 50 | 52 | 53 | 63 | 66 | 69 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 07 | 11 | 13 | 16 | 23 | 26 | 27 | 33 | 35 | 44 | 50 | 53 | 63 | 66 | 69 | 71 | 72 | 73 | 75 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 07 | 16 | 19 | 21 | 25 | 27 | 28 | 35 | 36 | 43 | 44 | 50 | 53 | 56 | 72 | 74 | 75 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 13 | 16 | 19 | 20 | 21 | 25 | 27 | 28 | 35 | 36 | 43 | 44 | 49 | 56 | 71 | 72 | 74 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.90e-04 | non-degenerate |
| `TimesFM3_ft` | 1.68e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.65e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.76e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 27, 35, 44, 72, 75
- **≥3/4 models**: (13 numbers) 02, 07, 16, 25, 27, 28, 35, 43, 44, 50, 53, 72, 75
- **≥2/4 models**: (27 numbers) 02, 03, 07, 11, 13, 16, 19, 21, 25, 27, 28, 33, 35, 36, 43, 44, 50, 53, 56, 63, 66, 69, 71, 72, 73, 74, 75


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
