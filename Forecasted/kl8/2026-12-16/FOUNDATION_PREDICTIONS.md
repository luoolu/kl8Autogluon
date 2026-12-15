# KL8 TimesFM 3.0 Predictions — 2026-12-16

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2156 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 10 | 12 | 17 | 25 | 27 | 33 | 35 | 42 | 44 | 51 | 53 | 56 | 57 | 66 | 71 | 73 | 77 |
| **TimesFM3_ft** | 07 | 09 | 10 | 11 | 16 | 17 | 19 | 27 | 35 | 36 | 42 | 44 | 50 | 56 | 57 | 59 | 66 | 71 | 72 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 03 | 09 | 10 | 12 | 17 | 19 | 26 | 27 | 28 | 29 | 35 | 44 | 50 | 56 | 63 | 66 | 77 | 78 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 09 | 10 | 17 | 19 | 26 | 27 | 28 | 29 | 32 | 35 | 42 | 44 | 56 | 63 | 66 | 77 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.67e-04 | non-degenerate |
| `TimesFM3_ft` | 6.31e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.85e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.17e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (9 numbers) 09, 10, 17, 27, 35, 44, 56, 66, 77
- **≥3/4 models**: (12 numbers) 02, 09, 10, 17, 19, 27, 35, 42, 44, 56, 66, 77
- **≥2/4 models**: (24 numbers) 01, 02, 03, 07, 09, 10, 12, 17, 19, 26, 27, 28, 29, 35, 42, 44, 50, 56, 57, 63, 66, 71, 77, 78


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
