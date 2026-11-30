# KL8 TimesFM 3.0 Predictions — 2026-12-01

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2141 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 12 | 14 | 17 | 19 | 25 | 27 | 35 | 44 | 53 | 56 | 62 | 63 | 71 | 72 | 73 | 77 |
| **TimesFM3_ft** | 02 | 06 | 09 | 10 | 11 | 12 | 14 | 17 | 19 | 23 | 35 | 44 | 49 | 56 | 63 | 71 | 72 | 74 | 77 | 78 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 09 | 10 | 14 | 15 | 16 | 21 | 35 | 37 | 41 | 44 | 48 | 50 | 52 | 71 | 74 | 78 | 79 | 80 |
| **TimesFM3_mv_ft** | 02 | 07 | 09 | 14 | 15 | 16 | 21 | 35 | 37 | 41 | 44 | 50 | 52 | 62 | 70 | 71 | 74 | 78 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.20e-04 | non-degenerate |
| `TimesFM3_ft` | 1.22e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.28e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.20e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 09, 14, 35, 44, 71
- **≥3/4 models**: (9 numbers) 02, 07, 09, 14, 35, 44, 71, 74, 78
- **≥2/4 models**: (28 numbers) 02, 07, 09, 10, 11, 12, 14, 15, 16, 17, 19, 21, 35, 37, 41, 44, 50, 52, 56, 62, 63, 71, 72, 74, 77, 78, 79, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
