# KL8 TimesFM 3.0 Predictions — 2026-12-30

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2170 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 05 | 09 | 10 | 11 | 12 | 17 | 19 | 23 | 27 | 35 | 44 | 53 | 56 | 58 | 71 | 72 | 73 | 76 | 80 |
| **TimesFM3_ft** | 02 | 08 | 09 | 10 | 11 | 17 | 23 | 27 | 33 | 37 | 48 | 51 | 53 | 56 | 58 | 63 | 72 | 73 | 74 | 75 |
| **TimesFM3_mv_zeroshot** | 05 | 09 | 10 | 14 | 17 | 19 | 23 | 27 | 33 | 37 | 40 | 44 | 45 | 50 | 52 | 56 | 68 | 73 | 77 | 80 |
| **TimesFM3_mv_ft** | 05 | 09 | 10 | 14 | 17 | 19 | 23 | 27 | 33 | 37 | 40 | 44 | 45 | 50 | 52 | 57 | 68 | 72 | 73 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.40e-04 | non-degenerate |
| `TimesFM3_ft` | 6.39e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.34e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.63e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 09, 10, 17, 23, 27, 73
- **≥3/4 models**: (14 numbers) 05, 09, 10, 17, 19, 23, 27, 33, 37, 44, 56, 72, 73, 80
- **≥2/4 models**: (24 numbers) 02, 05, 09, 10, 11, 14, 17, 19, 23, 27, 33, 37, 40, 44, 45, 50, 52, 53, 56, 58, 68, 72, 73, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
