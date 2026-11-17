# KL8 TimesFM 3.0 Predictions — 2026-11-18

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2128 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 10 | 11 | 14 | 25 | 27 | 33 | 35 | 44 | 53 | 58 | 61 | 62 | 63 | 72 | 73 | 75 | 78 | 80 |
| **TimesFM3_ft** | 02 | 07 | 10 | 14 | 18 | 19 | 23 | 26 | 27 | 28 | 35 | 50 | 58 | 61 | 62 | 63 | 72 | 73 | 78 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 03 | 07 | 10 | 27 | 33 | 35 | 37 | 39 | 43 | 50 | 51 | 56 | 58 | 61 | 67 | 68 | 69 | 80 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 07 | 10 | 16 | 27 | 28 | 33 | 35 | 37 | 39 | 43 | 51 | 56 | 61 | 67 | 71 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.81e-04 | non-degenerate |
| `TimesFM3_ft` | 5.84e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.43e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.25e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (7 numbers) 02, 07, 10, 27, 35, 61, 80
- **≥3/4 models**: (9 numbers) 02, 07, 10, 27, 33, 35, 58, 61, 80
- **≥2/4 models**: (25 numbers) 01, 02, 03, 07, 10, 14, 27, 28, 33, 35, 37, 39, 43, 50, 51, 56, 58, 61, 62, 63, 67, 72, 73, 78, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
