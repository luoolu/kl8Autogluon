# KL8 TimesFM 3.0 Predictions — 2026-12-23

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2163 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 10 | 11 | 12 | 14 | 17 | 26 | 27 | 33 | 35 | 44 | 48 | 53 | 56 | 57 | 73 | 76 | 77 |
| **TimesFM3_ft** | 02 | 04 | 07 | 09 | 10 | 13 | 17 | 19 | 28 | 32 | 33 | 37 | 48 | 49 | 53 | 56 | 57 | 73 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 09 | 12 | 15 | 17 | 19 | 26 | 27 | 32 | 33 | 35 | 36 | 44 | 56 | 57 | 63 | 69 | 73 | 80 |
| **TimesFM3_mv_ft** | 02 | 09 | 11 | 12 | 15 | 17 | 26 | 27 | 28 | 32 | 33 | 35 | 36 | 48 | 56 | 57 | 63 | 69 | 73 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 6.55e-04 | non-degenerate |
| `TimesFM3_ft` | 2.57e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 8.54e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 4.25e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (7 numbers) 02, 09, 17, 33, 56, 57, 73
- **≥3/4 models**: (14 numbers) 02, 07, 09, 12, 17, 26, 27, 32, 33, 35, 48, 56, 57, 73
- **≥2/4 models**: (27 numbers) 02, 07, 09, 10, 11, 12, 15, 17, 19, 26, 27, 28, 32, 33, 35, 36, 44, 48, 53, 56, 57, 63, 69, 73, 76, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
