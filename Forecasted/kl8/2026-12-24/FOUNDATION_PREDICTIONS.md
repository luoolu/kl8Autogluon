# KL8 TimesFM 3.0 Predictions — 2026-12-24

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2164 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 10 | 11 | 12 | 14 | 17 | 26 | 27 | 35 | 44 | 48 | 53 | 56 | 57 | 63 | 73 | 76 | 77 |
| **TimesFM3_ft** | 07 | 09 | 10 | 12 | 13 | 17 | 24 | 25 | 27 | 32 | 33 | 44 | 45 | 48 | 57 | 63 | 73 | 75 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 09 | 12 | 13 | 17 | 25 | 26 | 27 | 32 | 44 | 50 | 51 | 57 | 58 | 59 | 63 | 69 | 73 | 77 |
| **TimesFM3_mv_ft** | 02 | 05 | 07 | 09 | 13 | 17 | 21 | 25 | 26 | 27 | 32 | 44 | 50 | 51 | 58 | 59 | 63 | 69 | 73 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.84e-04 | non-degenerate |
| `TimesFM3_ft` | 1.10e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 8.60e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 4.10e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (8 numbers) 07, 09, 17, 27, 44, 63, 73, 77
- **≥3/4 models**: (15 numbers) 02, 07, 09, 12, 13, 17, 25, 26, 27, 32, 44, 57, 63, 73, 77
- **≥2/4 models**: (23 numbers) 02, 07, 09, 10, 12, 13, 17, 25, 26, 27, 32, 44, 48, 50, 51, 57, 58, 59, 63, 69, 73, 76, 77


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
