# KL8 TimesFM 3.0 Predictions — 2026-11-17

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2127 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 11 | 23 | 26 | 27 | 33 | 35 | 44 | 45 | 48 | 50 | 53 | 58 | 61 | 62 | 68 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 11 | 14 | 16 | 23 | 26 | 27 | 33 | 35 | 44 | 48 | 50 | 58 | 61 | 62 | 72 | 73 | 74 | 75 | 78 |
| **TimesFM3_mv_zeroshot** | 02 | 08 | 11 | 26 | 27 | 30 | 33 | 35 | 44 | 47 | 50 | 51 | 52 | 56 | 58 | 59 | 60 | 68 | 73 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 08 | 11 | 15 | 26 | 27 | 30 | 33 | 35 | 44 | 47 | 51 | 56 | 58 | 59 | 68 | 73 | 76 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.30e-04 | non-degenerate |
| `TimesFM3_ft` | 8.49e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.64e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.80e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (9 numbers) 02, 11, 26, 27, 33, 35, 44, 58, 73
- **≥3/4 models**: (11 numbers) 02, 11, 26, 27, 33, 35, 44, 50, 58, 68, 73
- **≥2/4 models**: (24 numbers) 02, 08, 11, 23, 26, 27, 30, 33, 35, 44, 47, 48, 50, 51, 56, 58, 59, 61, 62, 68, 72, 73, 75, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
