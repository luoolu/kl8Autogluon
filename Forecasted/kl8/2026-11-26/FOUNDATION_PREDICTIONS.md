# KL8 TimesFM 3.0 Predictions — 2026-11-26

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2136 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 12 | 14 | 17 | 25 | 27 | 28 | 33 | 35 | 44 | 53 | 58 | 62 | 63 | 71 | 72 | 73 |
| **TimesFM3_ft** | 02 | 03 | 09 | 10 | 14 | 16 | 17 | 25 | 33 | 35 | 39 | 48 | 50 | 54 | 61 | 62 | 71 | 73 | 77 | 78 |
| **TimesFM3_mv_zeroshot** | 02 | 11 | 12 | 14 | 16 | 21 | 27 | 28 | 33 | 35 | 37 | 44 | 52 | 53 | 61 | 62 | 69 | 73 | 79 | 80 |
| **TimesFM3_mv_ft** | 02 | 12 | 14 | 16 | 17 | 18 | 21 | 23 | 27 | 28 | 33 | 35 | 37 | 44 | 53 | 61 | 69 | 73 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.97e-04 | non-degenerate |
| `TimesFM3_ft` | 7.64e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.97e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.92e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 02, 14, 33, 35, 73
- **≥3/4 models**: (14 numbers) 02, 12, 14, 16, 17, 27, 28, 33, 35, 44, 53, 61, 62, 73
- **≥2/4 models**: (23 numbers) 02, 09, 11, 12, 14, 16, 17, 21, 25, 27, 28, 33, 35, 37, 44, 53, 61, 62, 69, 71, 73, 79, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
