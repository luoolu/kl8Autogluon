# KL8 TimesFM 3.0 Predictions — 2026-12-11

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2151 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 10 | 11 | 12 | 14 | 17 | 23 | 26 | 27 | 35 | 44 | 50 | 51 | 53 | 58 | 73 | 75 | 77 |
| **TimesFM3_ft** | 02 | 09 | 10 | 11 | 12 | 13 | 14 | 26 | 35 | 44 | 50 | 53 | 54 | 57 | 58 | 61 | 71 | 73 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 03 | 07 | 09 | 10 | 12 | 17 | 20 | 21 | 26 | 31 | 35 | 44 | 53 | 54 | 57 | 61 | 63 | 71 | 73 | 77 |
| **TimesFM3_mv_ft** | 03 | 10 | 12 | 16 | 20 | 21 | 26 | 31 | 32 | 33 | 35 | 37 | 53 | 54 | 57 | 61 | 63 | 71 | 73 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.56e-04 | non-degenerate |
| `TimesFM3_ft` | 5.84e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 3.93e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.05e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (7 numbers) 10, 12, 26, 35, 53, 73, 77
- **≥3/4 models**: (13 numbers) 09, 10, 12, 26, 35, 44, 53, 54, 57, 61, 71, 73, 77
- **≥2/4 models**: (26 numbers) 02, 03, 07, 09, 10, 11, 12, 14, 17, 20, 21, 26, 31, 35, 44, 50, 53, 54, 57, 58, 61, 63, 71, 73, 75, 77


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
