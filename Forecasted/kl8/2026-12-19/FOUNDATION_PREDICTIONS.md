# KL8 TimesFM 3.0 Predictions — 2026-12-19

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2159 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 05 | 07 | 09 | 11 | 12 | 14 | 17 | 26 | 27 | 33 | 35 | 48 | 53 | 56 | 57 | 73 | 75 | 77 |
| **TimesFM3_ft** | 02 | 04 | 06 | 07 | 09 | 11 | 14 | 17 | 27 | 33 | 42 | 44 | 50 | 51 | 56 | 57 | 58 | 61 | 74 | 75 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 04 | 07 | 09 | 11 | 12 | 17 | 26 | 30 | 31 | 35 | 36 | 37 | 56 | 58 | 60 | 61 | 73 | 74 |
| **TimesFM3_mv_ft** | 04 | 06 | 07 | 12 | 17 | 21 | 23 | 26 | 30 | 31 | 35 | 36 | 37 | 52 | 56 | 60 | 61 | 63 | 71 | 74 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.84e-04 | non-degenerate |
| `TimesFM3_ft` | 7.95e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.14e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.20e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 04, 07, 17, 56
- **≥3/4 models**: (12 numbers) 02, 04, 07, 09, 11, 12, 17, 26, 35, 56, 61, 74
- **≥2/4 models**: (25 numbers) 02, 04, 06, 07, 09, 11, 12, 14, 17, 26, 27, 30, 31, 33, 35, 36, 37, 56, 57, 58, 60, 61, 73, 74, 75


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
