# KL8 TimesFM 3.0 Predictions — 2026-12-27

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2167 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 05 | 07 | 09 | 10 | 11 | 12 | 14 | 17 | 26 | 27 | 35 | 44 | 48 | 56 | 57 | 63 | 73 | 77 |
| **TimesFM3_ft** | 04 | 05 | 07 | 08 | 09 | 11 | 12 | 17 | 26 | 33 | 35 | 37 | 44 | 48 | 49 | 51 | 56 | 73 | 74 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 04 | 05 | 07 | 08 | 09 | 11 | 12 | 17 | 22 | 26 | 27 | 33 | 35 | 44 | 49 | 51 | 58 | 73 | 80 |
| **TimesFM3_mv_ft** | 02 | 04 | 05 | 07 | 08 | 09 | 11 | 12 | 17 | 22 | 33 | 35 | 37 | 42 | 49 | 50 | 51 | 58 | 74 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.86e-04 | non-degenerate |
| `TimesFM3_ft` | 1.11e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.54e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.04e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (8 numbers) 04, 05, 07, 09, 11, 12, 17, 35
- **≥3/4 models**: (16 numbers) 02, 04, 05, 07, 08, 09, 11, 12, 17, 26, 33, 35, 44, 49, 51, 73
- **≥2/4 models**: (25 numbers) 02, 04, 05, 07, 08, 09, 11, 12, 17, 22, 26, 27, 33, 35, 37, 44, 48, 49, 51, 56, 58, 73, 74, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
