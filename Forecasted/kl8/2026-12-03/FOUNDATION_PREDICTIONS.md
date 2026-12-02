# KL8 TimesFM 3.0 Predictions — 2026-12-03

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2143 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 10 | 11 | 12 | 14 | 17 | 19 | 25 | 33 | 35 | 44 | 48 | 51 | 53 | 56 | 62 | 73 | 77 |
| **TimesFM3_ft** | 02 | 03 | 09 | 10 | 12 | 14 | 17 | 19 | 25 | 35 | 44 | 48 | 51 | 54 | 56 | 61 | 62 | 66 | 73 | 77 |
| **TimesFM3_mv_zeroshot** | 05 | 07 | 10 | 11 | 12 | 17 | 27 | 31 | 33 | 35 | 37 | 44 | 49 | 52 | 56 | 61 | 64 | 69 | 71 | 73 |
| **TimesFM3_mv_ft** | 05 | 10 | 11 | 12 | 17 | 20 | 27 | 31 | 33 | 35 | 37 | 44 | 49 | 51 | 52 | 54 | 61 | 64 | 69 | 71 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.13e-04 | non-degenerate |
| `TimesFM3_ft` | 1.25e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.58e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.81e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 10, 12, 17, 35, 44
- **≥3/4 models**: (11 numbers) 10, 11, 12, 17, 33, 35, 44, 51, 56, 61, 73
- **≥2/4 models**: (30 numbers) 02, 05, 07, 09, 10, 11, 12, 14, 17, 19, 25, 27, 31, 33, 35, 37, 44, 48, 49, 51, 52, 54, 56, 61, 62, 64, 69, 71, 73, 77


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
