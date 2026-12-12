# KL8 TimesFM 3.0 Predictions — 2026-12-13

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2153 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 09 | 10 | 11 | 12 | 14 | 17 | 19 | 23 | 27 | 33 | 35 | 42 | 44 | 48 | 53 | 56 | 73 | 75 | 77 |
| **TimesFM3_ft** | 02 | 03 | 09 | 11 | 17 | 19 | 23 | 26 | 27 | 33 | 35 | 42 | 50 | 54 | 56 | 57 | 58 | 61 | 74 | 75 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 08 | 09 | 12 | 14 | 18 | 19 | 27 | 33 | 35 | 44 | 46 | 50 | 51 | 56 | 57 | 63 | 77 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 08 | 09 | 11 | 12 | 14 | 16 | 18 | 19 | 33 | 35 | 50 | 51 | 53 | 56 | 57 | 63 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.21e-04 | non-degenerate |
| `TimesFM3_ft` | 6.17e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.26e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.92e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 09, 19, 33, 35, 56
- **≥3/4 models**: (14 numbers) 02, 03, 09, 11, 12, 14, 19, 27, 33, 35, 50, 56, 57, 77
- **≥2/4 models**: (25 numbers) 02, 03, 08, 09, 11, 12, 14, 17, 18, 19, 23, 27, 33, 35, 42, 44, 50, 51, 53, 56, 57, 63, 75, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
