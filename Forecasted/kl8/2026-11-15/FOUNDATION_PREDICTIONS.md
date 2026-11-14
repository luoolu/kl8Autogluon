# KL8 TimesFM 3.0 Predictions — 2026-11-15

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2125 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 03 | 07 | 08 | 11 | 14 | 17 | 27 | 33 | 35 | 47 | 48 | 52 | 53 | 58 | 61 | 68 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 03 | 08 | 11 | 14 | 27 | 32 | 33 | 34 | 47 | 48 | 52 | 53 | 56 | 61 | 69 | 72 | 73 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 03 | 07 | 08 | 11 | 22 | 26 | 27 | 28 | 33 | 34 | 43 | 52 | 56 | 69 | 72 | 73 | 75 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 07 | 08 | 12 | 19 | 22 | 26 | 27 | 28 | 33 | 39 | 43 | 56 | 69 | 71 | 72 | 73 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.02e-04 | non-degenerate |
| `TimesFM3_ft` | 1.16e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.88e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 4.15e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (7 numbers) 02, 03, 08, 27, 33, 72, 73
- **≥3/4 models**: (13 numbers) 02, 03, 07, 08, 11, 27, 33, 52, 56, 69, 72, 73, 75
- **≥2/4 models**: (25 numbers) 02, 03, 07, 08, 11, 14, 22, 26, 27, 28, 33, 34, 43, 47, 48, 52, 53, 56, 61, 69, 72, 73, 75, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
