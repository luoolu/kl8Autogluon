# KL8 TimesFM 3.0 Predictions — 2026-11-29

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2139 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 08 | 09 | 11 | 12 | 14 | 16 | 17 | 25 | 27 | 35 | 44 | 49 | 56 | 62 | 69 | 71 | 72 | 73 |
| **TimesFM3_ft** | 02 | 08 | 09 | 11 | 12 | 14 | 16 | 17 | 21 | 23 | 25 | 26 | 35 | 44 | 49 | 51 | 54 | 61 | 69 | 73 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 07 | 09 | 11 | 12 | 16 | 17 | 21 | 27 | 33 | 34 | 35 | 37 | 39 | 48 | 50 | 61 | 68 | 74 |
| **TimesFM3_mv_ft** | 02 | 05 | 07 | 09 | 11 | 12 | 17 | 21 | 27 | 28 | 33 | 34 | 37 | 39 | 48 | 50 | 61 | 68 | 71 | 74 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.65e-04 | non-degenerate |
| `TimesFM3_ft` | 1.13e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.87e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.81e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 02, 09, 11, 12, 17
- **≥3/4 models**: (11 numbers) 02, 07, 09, 11, 12, 16, 17, 21, 27, 35, 61
- **≥2/4 models**: (28 numbers) 02, 05, 07, 08, 09, 11, 12, 14, 16, 17, 21, 25, 27, 33, 34, 35, 37, 39, 44, 48, 49, 50, 61, 68, 69, 71, 73, 74


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
