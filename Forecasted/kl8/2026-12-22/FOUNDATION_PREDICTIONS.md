# KL8 TimesFM 3.0 Predictions — 2026-12-22

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2162 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 05 | 09 | 11 | 12 | 14 | 17 | 27 | 33 | 35 | 44 | 53 | 56 | 57 | 58 | 63 | 73 | 75 | 77 |
| **TimesFM3_ft** | 05 | 09 | 12 | 14 | 17 | 21 | 27 | 32 | 33 | 44 | 45 | 48 | 49 | 51 | 57 | 58 | 69 | 73 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 07 | 09 | 11 | 12 | 17 | 19 | 21 | 23 | 31 | 33 | 35 | 44 | 50 | 56 | 59 | 69 | 73 | 75 |
| **TimesFM3_mv_ft** | 02 | 05 | 07 | 09 | 17 | 21 | 23 | 25 | 31 | 33 | 35 | 44 | 50 | 54 | 56 | 59 | 69 | 73 | 74 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 6.20e-04 | non-degenerate |
| `TimesFM3_ft` | 1.88e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.80e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.37e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (7 numbers) 05, 09, 17, 33, 44, 73, 75
- **≥3/4 models**: (13 numbers) 02, 05, 09, 12, 17, 21, 33, 35, 44, 56, 69, 73, 75
- **≥2/4 models**: (24 numbers) 02, 05, 07, 09, 11, 12, 14, 17, 21, 23, 27, 31, 33, 35, 44, 50, 56, 57, 58, 59, 69, 73, 75, 77


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
