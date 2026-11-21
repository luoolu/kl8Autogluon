# KL8 TimesFM 3.0 Predictions — 2026-11-22

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2132 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 09 | 11 | 12 | 17 | 25 | 27 | 28 | 33 | 35 | 41 | 44 | 48 | 53 | 57 | 58 | 62 | 63 | 72 | 73 |
| **TimesFM3_ft** | 02 | 03 | 09 | 11 | 12 | 16 | 17 | 25 | 27 | 35 | 37 | 41 | 43 | 44 | 50 | 62 | 63 | 72 | 73 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 11 | 13 | 19 | 23 | 26 | 27 | 28 | 33 | 36 | 45 | 47 | 56 | 61 | 73 | 76 | 77 | 79 | 80 |
| **TimesFM3_mv_ft** | 02 | 07 | 13 | 17 | 19 | 23 | 26 | 27 | 33 | 43 | 44 | 45 | 47 | 56 | 61 | 73 | 76 | 77 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.12e-04 | non-degenerate |
| `TimesFM3_ft` | 1.21e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.14e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.05e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 02, 27, 73
- **≥3/4 models**: (8 numbers) 02, 11, 17, 27, 33, 44, 73, 77
- **≥2/4 models**: (30 numbers) 02, 07, 09, 11, 12, 13, 17, 19, 23, 25, 26, 27, 28, 33, 35, 41, 43, 44, 45, 47, 56, 61, 62, 63, 72, 73, 76, 77, 79, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
