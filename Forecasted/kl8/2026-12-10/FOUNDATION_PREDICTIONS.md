# KL8 TimesFM 3.0 Predictions — 2026-12-10

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2150 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 09 | 10 | 11 | 12 | 13 | 14 | 17 | 23 | 27 | 35 | 44 | 49 | 53 | 56 | 58 | 62 | 73 | 75 | 77 |
| **TimesFM3_ft** | 02 | 03 | 08 | 09 | 13 | 15 | 17 | 19 | 23 | 27 | 44 | 45 | 53 | 54 | 58 | 62 | 69 | 73 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 07 | 08 | 10 | 11 | 12 | 13 | 15 | 27 | 50 | 52 | 53 | 56 | 57 | 62 | 63 | 65 | 69 | 73 | 79 | 80 |
| **TimesFM3_mv_ft** | 07 | 08 | 10 | 12 | 13 | 15 | 27 | 36 | 44 | 45 | 50 | 52 | 53 | 56 | 57 | 69 | 73 | 77 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.03e-04 | non-degenerate |
| `TimesFM3_ft` | 5.06e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.00e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.76e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 13, 27, 53, 73
- **≥3/4 models**: (13 numbers) 08, 10, 12, 13, 15, 27, 44, 53, 56, 62, 69, 73, 77
- **≥2/4 models**: (27 numbers) 02, 07, 08, 09, 10, 11, 12, 13, 15, 17, 23, 27, 44, 45, 50, 52, 53, 56, 57, 58, 62, 69, 73, 75, 77, 79, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
