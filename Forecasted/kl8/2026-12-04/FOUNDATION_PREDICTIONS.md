# KL8 TimesFM 3.0 Predictions — 2026-12-04

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2144 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 08 | 09 | 11 | 12 | 14 | 17 | 25 | 26 | 27 | 28 | 33 | 35 | 44 | 53 | 56 | 62 | 73 | 77 |
| **TimesFM3_ft** | 02 | 07 | 08 | 09 | 12 | 14 | 17 | 25 | 27 | 28 | 32 | 35 | 44 | 46 | 53 | 63 | 69 | 72 | 77 | 78 |
| **TimesFM3_mv_zeroshot** | 09 | 14 | 19 | 23 | 27 | 33 | 35 | 44 | 49 | 51 | 53 | 61 | 63 | 69 | 71 | 72 | 73 | 77 | 79 | 80 |
| **TimesFM3_mv_ft** | 09 | 14 | 19 | 23 | 27 | 33 | 44 | 49 | 51 | 53 | 57 | 63 | 69 | 71 | 72 | 73 | 76 | 77 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.28e-04 | non-degenerate |
| `TimesFM3_ft` | 8.83e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.72e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.30e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 09, 14, 27, 44, 53, 77
- **≥3/4 models**: (12 numbers) 09, 14, 27, 33, 35, 44, 53, 63, 69, 72, 73, 77
- **≥2/4 models**: (26 numbers) 02, 07, 08, 09, 12, 14, 17, 19, 23, 25, 27, 28, 33, 35, 44, 49, 51, 53, 63, 69, 71, 72, 73, 77, 79, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
