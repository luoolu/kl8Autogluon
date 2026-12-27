# KL8 TimesFM 3.0 Predictions — 2026-12-28

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2168 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 04 | 05 | 09 | 10 | 11 | 12 | 14 | 17 | 19 | 27 | 35 | 44 | 53 | 56 | 63 | 65 | 72 | 73 | 76 | 77 |
| **TimesFM3_ft** | 01 | 05 | 07 | 08 | 09 | 10 | 11 | 12 | 17 | 26 | 32 | 33 | 35 | 48 | 53 | 56 | 58 | 65 | 74 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 09 | 10 | 11 | 12 | 14 | 17 | 23 | 27 | 35 | 38 | 42 | 44 | 51 | 53 | 61 | 65 | 77 | 80 |
| **TimesFM3_mv_ft** | 09 | 10 | 11 | 12 | 14 | 17 | 23 | 27 | 32 | 35 | 37 | 42 | 51 | 52 | 53 | 61 | 65 | 74 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.94e-04 | non-degenerate |
| `TimesFM3_ft` | 7.29e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.29e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.45e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (9 numbers) 09, 10, 11, 12, 17, 35, 53, 65, 77
- **≥3/4 models**: (11 numbers) 09, 10, 11, 12, 14, 17, 27, 35, 53, 65, 77
- **≥2/4 models**: (22 numbers) 05, 07, 09, 10, 11, 12, 14, 17, 23, 27, 32, 35, 42, 44, 51, 53, 56, 61, 65, 74, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
