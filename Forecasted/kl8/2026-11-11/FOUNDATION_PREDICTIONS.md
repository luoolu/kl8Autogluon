# KL8 TimesFM 3.0 Predictions — 2026-11-11

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2121 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 08 | 09 | 11 | 12 | 16 | 25 | 27 | 33 | 35 | 41 | 43 | 45 | 50 | 51 | 61 | 72 | 73 | 74 |
| **TimesFM3_ft** | 02 | 05 | 06 | 08 | 11 | 16 | 19 | 26 | 27 | 28 | 37 | 43 | 45 | 50 | 53 | 71 | 72 | 73 | 74 | 76 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 07 | 11 | 16 | 18 | 19 | 21 | 27 | 33 | 56 | 60 | 61 | 64 | 67 | 72 | 73 | 74 | 78 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 05 | 07 | 11 | 16 | 18 | 19 | 21 | 27 | 33 | 56 | 61 | 64 | 67 | 72 | 73 | 77 | 78 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.06e-04 | non-degenerate |
| `TimesFM3_ft` | 8.55e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.62e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.61e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 11, 16, 27, 72, 73
- **≥3/4 models**: (11 numbers) 02, 07, 11, 16, 19, 27, 33, 61, 72, 73, 74
- **≥2/4 models**: (24 numbers) 02, 03, 05, 07, 08, 11, 16, 18, 19, 21, 27, 33, 43, 45, 50, 56, 61, 64, 67, 72, 73, 74, 78, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
