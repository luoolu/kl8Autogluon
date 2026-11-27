# KL8 TimesFM 3.0 Predictions — 2026-11-28

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2138 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 09 | 11 | 12 | 14 | 16 | 17 | 25 | 27 | 33 | 35 | 44 | 49 | 50 | 53 | 62 | 63 | 71 | 72 | 73 |
| **TimesFM3_ft** | 02 | 09 | 12 | 14 | 16 | 17 | 23 | 25 | 27 | 35 | 37 | 44 | 45 | 49 | 54 | 62 | 63 | 69 | 73 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 09 | 16 | 19 | 27 | 33 | 35 | 37 | 41 | 45 | 48 | 53 | 54 | 58 | 61 | 62 | 74 | 77 | 79 | 80 |
| **TimesFM3_mv_ft** | 02 | 16 | 19 | 27 | 33 | 35 | 37 | 39 | 41 | 45 | 53 | 54 | 58 | 61 | 62 | 66 | 74 | 77 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.33e-04 | non-degenerate |
| `TimesFM3_ft` | 9.13e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.87e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.75e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 02, 16, 27, 35, 62
- **≥3/4 models**: (12 numbers) 02, 09, 16, 27, 33, 35, 37, 45, 53, 54, 62, 77
- **≥2/4 models**: (27 numbers) 02, 09, 12, 14, 16, 17, 19, 25, 27, 33, 35, 37, 41, 44, 45, 49, 53, 54, 58, 61, 62, 63, 73, 74, 77, 79, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
