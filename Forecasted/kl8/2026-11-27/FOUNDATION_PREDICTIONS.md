# KL8 TimesFM 3.0 Predictions — 2026-11-27

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2137 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 17 | 19 | 25 | 27 | 28 | 33 | 35 | 44 | 53 | 56 | 58 | 62 | 66 | 71 | 73 | 77 |
| **TimesFM3_ft** | 02 | 09 | 11 | 12 | 16 | 17 | 18 | 19 | 25 | 28 | 33 | 35 | 44 | 45 | 54 | 58 | 62 | 66 | 73 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 10 | 19 | 23 | 27 | 28 | 35 | 37 | 41 | 50 | 51 | 58 | 62 | 63 | 67 | 68 | 74 | 75 | 80 |
| **TimesFM3_mv_ft** | 02 | 06 | 07 | 10 | 13 | 19 | 23 | 27 | 28 | 35 | 37 | 41 | 50 | 51 | 58 | 63 | 67 | 68 | 74 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.24e-04 | non-degenerate |
| `TimesFM3_ft` | 9.45e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.25e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.49e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 02, 19, 28, 35, 58
- **≥3/4 models**: (8 numbers) 02, 07, 19, 27, 28, 35, 58, 62
- **≥2/4 models**: (28 numbers) 02, 07, 09, 10, 11, 17, 19, 23, 25, 27, 28, 33, 35, 37, 41, 44, 50, 51, 58, 62, 63, 66, 67, 68, 73, 74, 75, 77


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
