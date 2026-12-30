# KL8 TimesFM 3.0 Predictions — 2026-12-31

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2171 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 07 | 08 | 09 | 10 | 11 | 12 | 17 | 19 | 23 | 26 | 27 | 35 | 44 | 53 | 58 | 63 | 73 | 76 |
| **TimesFM3_ft** | 02 | 05 | 08 | 09 | 10 | 11 | 17 | 19 | 23 | 26 | 27 | 28 | 37 | 49 | 58 | 59 | 63 | 65 | 73 | 76 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 09 | 12 | 15 | 20 | 27 | 35 | 37 | 38 | 39 | 49 | 57 | 58 | 59 | 63 | 65 | 72 | 73 | 80 |
| **TimesFM3_mv_ft** | 01 | 09 | 19 | 20 | 27 | 28 | 32 | 35 | 37 | 38 | 39 | 49 | 57 | 58 | 59 | 65 | 71 | 72 | 73 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.84e-04 | non-degenerate |
| `TimesFM3_ft` | 6.58e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.94e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.30e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 09, 27, 58, 73
- **≥3/4 models**: (12 numbers) 02, 09, 19, 27, 35, 37, 49, 58, 59, 63, 65, 73
- **≥2/4 models**: (28 numbers) 02, 05, 08, 09, 10, 11, 12, 17, 19, 20, 23, 26, 27, 28, 35, 37, 38, 39, 49, 57, 58, 59, 63, 65, 72, 73, 76, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
