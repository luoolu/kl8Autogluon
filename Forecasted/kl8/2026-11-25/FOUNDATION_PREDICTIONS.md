# KL8 TimesFM 3.0 Predictions — 2026-11-25

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2135 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 17 | 25 | 27 | 33 | 35 | 44 | 48 | 51 | 53 | 54 | 57 | 58 | 62 | 69 | 73 | 75 |
| **TimesFM3_ft** | 02 | 09 | 10 | 14 | 17 | 25 | 27 | 33 | 35 | 39 | 43 | 51 | 54 | 58 | 59 | 62 | 69 | 75 | 77 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 07 | 09 | 19 | 23 | 26 | 27 | 34 | 35 | 39 | 43 | 47 | 52 | 53 | 58 | 64 | 69 | 75 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 05 | 07 | 09 | 19 | 23 | 27 | 33 | 35 | 39 | 40 | 43 | 47 | 52 | 53 | 64 | 69 | 75 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.20e-04 | non-degenerate |
| `TimesFM3_ft` | 1.29e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.70e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 4.17e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 09, 27, 35, 69, 75
- **≥3/4 models**: (13 numbers) 02, 07, 09, 27, 33, 35, 39, 43, 53, 58, 69, 75, 80
- **≥2/4 models**: (24 numbers) 02, 05, 07, 09, 17, 19, 23, 25, 27, 33, 35, 39, 43, 47, 51, 52, 53, 54, 58, 62, 64, 69, 75, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
