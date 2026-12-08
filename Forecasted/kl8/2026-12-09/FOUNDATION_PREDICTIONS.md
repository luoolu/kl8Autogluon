# KL8 TimesFM 3.0 Predictions — 2026-12-09

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2149 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 08 | 09 | 10 | 11 | 12 | 14 | 17 | 23 | 25 | 26 | 27 | 35 | 44 | 53 | 56 | 58 | 62 | 73 | 77 |
| **TimesFM3_ft** | 02 | 08 | 09 | 10 | 11 | 14 | 23 | 26 | 27 | 33 | 35 | 44 | 46 | 48 | 58 | 62 | 63 | 69 | 73 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 10 | 11 | 12 | 14 | 16 | 28 | 33 | 35 | 44 | 45 | 48 | 59 | 63 | 66 | 71 | 77 | 78 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 10 | 11 | 12 | 14 | 16 | 25 | 28 | 33 | 41 | 44 | 45 | 48 | 59 | 63 | 71 | 77 | 78 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.94e-04 | non-degenerate |
| `TimesFM3_ft` | 4.01e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 3.31e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 1.85e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 10, 11, 14, 44, 77
- **≥3/4 models**: (11 numbers) 02, 10, 11, 12, 14, 33, 35, 44, 48, 63, 77
- **≥2/4 models**: (27 numbers) 02, 08, 09, 10, 11, 12, 14, 16, 23, 25, 26, 27, 28, 33, 35, 44, 45, 48, 58, 59, 62, 63, 71, 73, 77, 78, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
