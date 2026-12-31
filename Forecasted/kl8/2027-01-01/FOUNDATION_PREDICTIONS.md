# KL8 TimesFM 3.0 Predictions — 2027-01-01

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2172 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 04 | 09 | 10 | 11 | 12 | 17 | 19 | 23 | 27 | 34 | 35 | 44 | 48 | 56 | 58 | 63 | 72 | 73 | 76 | 80 |
| **TimesFM3_ft** | 05 | 08 | 09 | 10 | 11 | 13 | 17 | 19 | 23 | 26 | 27 | 28 | 35 | 53 | 56 | 63 | 69 | 72 | 75 | 76 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 09 | 12 | 13 | 19 | 23 | 27 | 35 | 50 | 52 | 56 | 57 | 64 | 65 | 70 | 72 | 75 | 77 | 80 |
| **TimesFM3_mv_ft** | 02 | 07 | 09 | 13 | 19 | 22 | 23 | 27 | 28 | 33 | 50 | 52 | 57 | 63 | 64 | 65 | 70 | 72 | 75 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.08e-04 | non-degenerate |
| `TimesFM3_ft` | 8.66e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.58e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.53e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 09, 19, 23, 27, 72
- **≥3/4 models**: (10 numbers) 09, 13, 19, 23, 27, 35, 56, 63, 72, 75
- **≥2/4 models**: (26 numbers) 02, 07, 09, 10, 11, 12, 13, 17, 19, 23, 27, 28, 35, 50, 52, 56, 57, 63, 64, 65, 70, 72, 75, 76, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
