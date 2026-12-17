# KL8 TimesFM 3.0 Predictions — 2026-12-18

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2158 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 05 | 09 | 12 | 14 | 17 | 19 | 21 | 27 | 33 | 35 | 48 | 53 | 56 | 57 | 58 | 73 | 77 | 80 |
| **TimesFM3_ft** | 04 | 05 | 08 | 09 | 11 | 13 | 14 | 17 | 33 | 34 | 44 | 49 | 53 | 56 | 57 | 73 | 74 | 75 | 77 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 09 | 11 | 12 | 23 | 25 | 27 | 28 | 34 | 35 | 46 | 49 | 50 | 53 | 56 | 65 | 73 | 74 | 80 |
| **TimesFM3_mv_ft** | 02 | 03 | 10 | 11 | 13 | 22 | 23 | 28 | 32 | 34 | 46 | 49 | 50 | 53 | 56 | 60 | 65 | 69 | 74 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.80e-04 | non-degenerate |
| `TimesFM3_ft` | 5.25e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.27e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.32e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 53, 56, 80
- **≥3/4 models**: (10 numbers) 02, 09, 11, 34, 49, 53, 56, 73, 74, 80
- **≥2/4 models**: (27 numbers) 02, 03, 04, 05, 09, 11, 12, 13, 14, 17, 23, 27, 28, 33, 34, 35, 46, 49, 50, 53, 56, 57, 65, 73, 74, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
