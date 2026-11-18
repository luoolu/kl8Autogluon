# KL8 TimesFM 3.0 Predictions — 2026-11-19

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2129 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 08 | 09 | 11 | 18 | 25 | 27 | 33 | 35 | 44 | 48 | 53 | 58 | 61 | 62 | 63 | 66 | 72 | 73 | 75 |
| **TimesFM3_ft** | 02 | 11 | 18 | 25 | 26 | 27 | 37 | 39 | 44 | 48 | 53 | 54 | 58 | 61 | 62 | 66 | 72 | 73 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 05 | 07 | 10 | 16 | 22 | 27 | 28 | 37 | 39 | 41 | 44 | 50 | 53 | 61 | 66 | 73 | 74 | 80 |
| **TimesFM3_mv_ft** | 01 | 02 | 05 | 10 | 14 | 16 | 22 | 23 | 27 | 28 | 37 | 39 | 41 | 48 | 53 | 61 | 66 | 73 | 74 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.18e-04 | non-degenerate |
| `TimesFM3_ft` | 8.01e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.60e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.52e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 27, 53, 61, 66, 73
- **≥3/4 models**: (10 numbers) 02, 27, 37, 39, 44, 48, 53, 61, 66, 73
- **≥2/4 models**: (26 numbers) 01, 02, 05, 10, 11, 16, 18, 22, 25, 27, 28, 37, 39, 41, 44, 48, 53, 58, 61, 62, 66, 72, 73, 74, 75, 77


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
