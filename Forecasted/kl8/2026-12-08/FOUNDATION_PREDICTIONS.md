# KL8 TimesFM 3.0 Predictions — 2026-12-08

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2148 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: trained `lora_2026327` on 2148 draws



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 08 | 09 | 10 | 11 | 14 | 17 | 25 | 26 | 33 | 35 | 44 | 45 | 50 | 53 | 58 | 62 | 71 | 73 | 77 |
| **TimesFM3_ft** | 02 | 03 | 08 | 09 | 10 | 11 | 14 | 26 | 33 | 35 | 44 | 45 | 46 | 50 | 51 | 53 | 58 | 63 | 69 | 72 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 07 | 09 | 10 | 11 | 18 | 25 | 28 | 35 | 37 | 44 | 45 | 48 | 50 | 53 | 58 | 63 | 68 | 79 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 10 | 18 | 19 | 21 | 25 | 28 | 32 | 35 | 37 | 45 | 48 | 49 | 50 | 53 | 68 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.18e-04 | non-degenerate |
| `TimesFM3_ft` | 5.62e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.54e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.64e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 10, 35, 45, 50, 53
- **≥3/4 models**: (11 numbers) 02, 09, 10, 11, 25, 35, 44, 45, 50, 53, 58
- **≥2/4 models**: (24 numbers) 01, 02, 03, 08, 09, 10, 11, 14, 18, 25, 26, 28, 33, 35, 37, 44, 45, 48, 50, 53, 58, 63, 68, 79


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
