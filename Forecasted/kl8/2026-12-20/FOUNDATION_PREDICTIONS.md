# KL8 TimesFM 3.0 Predictions — 2026-12-20

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2160 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 05 | 07 | 09 | 12 | 14 | 17 | 19 | 25 | 27 | 31 | 33 | 35 | 44 | 57 | 73 | 75 | 77 | 80 |
| **TimesFM3_ft** | 02 | 05 | 07 | 09 | 11 | 17 | 25 | 27 | 31 | 33 | 37 | 42 | 44 | 45 | 57 | 58 | 73 | 75 | 77 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 07 | 08 | 09 | 12 | 13 | 16 | 17 | 21 | 26 | 27 | 33 | 35 | 37 | 51 | 57 | 74 | 77 | 80 |
| **TimesFM3_mv_ft** | 02 | 05 | 07 | 08 | 09 | 12 | 13 | 16 | 17 | 21 | 26 | 27 | 33 | 35 | 37 | 42 | 51 | 57 | 73 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.43e-04 | non-degenerate |
| `TimesFM3_ft` | 8.51e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.18e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.29e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (9 numbers) 02, 05, 07, 09, 17, 27, 33, 57, 80
- **≥3/4 models**: (14 numbers) 02, 05, 07, 09, 12, 17, 27, 33, 35, 37, 57, 73, 77, 80
- **≥2/4 models**: (25 numbers) 02, 05, 07, 08, 09, 12, 13, 16, 17, 21, 25, 26, 27, 31, 33, 35, 37, 42, 44, 51, 57, 73, 75, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
