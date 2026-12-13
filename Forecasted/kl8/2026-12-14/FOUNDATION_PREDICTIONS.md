# KL8 TimesFM 3.0 Predictions — 2026-12-14

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2154 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 09 | 10 | 11 | 14 | 16 | 17 | 19 | 22 | 27 | 30 | 33 | 35 | 42 | 44 | 48 | 53 | 57 | 73 | 77 |
| **TimesFM3_ft** | 02 | 05 | 06 | 07 | 09 | 10 | 14 | 16 | 17 | 22 | 33 | 35 | 42 | 57 | 62 | 69 | 74 | 75 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 07 | 09 | 11 | 12 | 16 | 20 | 22 | 26 | 27 | 33 | 35 | 42 | 50 | 53 | 57 | 73 | 74 | 80 |
| **TimesFM3_mv_ft** | 05 | 07 | 09 | 12 | 14 | 20 | 22 | 23 | 26 | 27 | 33 | 35 | 42 | 44 | 50 | 57 | 71 | 72 | 74 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.70e-04 | non-degenerate |
| `TimesFM3_ft` | 6.57e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.51e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.61e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 09, 22, 33, 35, 42, 57
- **≥3/4 models**: (13 numbers) 02, 05, 07, 09, 14, 16, 22, 27, 33, 35, 42, 57, 74
- **≥2/4 models**: (25 numbers) 02, 05, 07, 09, 10, 11, 12, 14, 16, 17, 20, 22, 26, 27, 33, 35, 42, 44, 50, 53, 57, 73, 74, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
