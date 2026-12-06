# KL8 TimesFM 3.0 Predictions — 2026-12-07

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2147 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 08 | 09 | 10 | 11 | 14 | 17 | 25 | 27 | 35 | 44 | 45 | 49 | 51 | 53 | 56 | 62 | 73 | 77 |
| **TimesFM3_ft** | 02 | 08 | 09 | 10 | 11 | 17 | 23 | 28 | 34 | 35 | 44 | 45 | 46 | 50 | 51 | 61 | 69 | 73 | 74 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 08 | 09 | 10 | 11 | 12 | 17 | 20 | 21 | 23 | 25 | 33 | 35 | 42 | 44 | 48 | 51 | 72 | 74 | 80 |
| **TimesFM3_mv_ft** | 01 | 08 | 09 | 10 | 11 | 20 | 23 | 25 | 30 | 33 | 35 | 42 | 44 | 48 | 51 | 66 | 69 | 72 | 74 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.19e-04 | non-degenerate |
| `TimesFM3_ft` | 7.79e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.95e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.48e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (7 numbers) 08, 09, 10, 11, 35, 44, 51
- **≥3/4 models**: (11 numbers) 08, 09, 10, 11, 17, 23, 25, 35, 44, 51, 74
- **≥2/4 models**: (23 numbers) 01, 02, 08, 09, 10, 11, 17, 20, 23, 25, 33, 35, 42, 44, 45, 48, 51, 69, 72, 73, 74, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
