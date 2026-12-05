# KL8 TimesFM 3.0 Predictions — 2026-12-06

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2146 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 08 | 09 | 10 | 11 | 14 | 17 | 25 | 27 | 35 | 44 | 49 | 53 | 62 | 63 | 71 | 73 | 77 | 80 |
| **TimesFM3_ft** | 02 | 03 | 07 | 08 | 09 | 11 | 15 | 17 | 18 | 23 | 25 | 26 | 27 | 44 | 49 | 51 | 63 | 69 | 71 | 73 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 08 | 17 | 18 | 19 | 20 | 25 | 33 | 34 | 35 | 49 | 51 | 56 | 59 | 68 | 69 | 77 | 79 | 80 |
| **TimesFM3_mv_ft** | 02 | 07 | 08 | 18 | 19 | 20 | 21 | 25 | 33 | 34 | 35 | 49 | 51 | 59 | 68 | 69 | 71 | 77 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.63e-04 | non-degenerate |
| `TimesFM3_ft` | 1.12e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.31e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.51e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 02, 07, 08, 25, 49
- **≥3/4 models**: (13 numbers) 02, 07, 08, 17, 18, 25, 35, 49, 51, 69, 71, 77, 80
- **≥2/4 models**: (26 numbers) 02, 07, 08, 09, 11, 17, 18, 19, 20, 25, 27, 33, 34, 35, 44, 49, 51, 59, 63, 68, 69, 71, 73, 77, 79, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
