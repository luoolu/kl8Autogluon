# KL8 TimesFM 3.0 Predictions — 2026-12-15

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2155 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 09 | 10 | 11 | 12 | 14 | 16 | 17 | 19 | 21 | 27 | 28 | 35 | 44 | 51 | 53 | 56 | 73 | 77 |
| **TimesFM3_ft** | 02 | 06 | 09 | 10 | 16 | 17 | 19 | 21 | 25 | 26 | 27 | 35 | 44 | 45 | 51 | 56 | 58 | 63 | 72 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 09 | 10 | 12 | 15 | 16 | 17 | 18 | 19 | 28 | 33 | 35 | 46 | 48 | 49 | 51 | 56 | 63 | 72 | 80 |
| **TimesFM3_mv_ft** | 02 | 09 | 10 | 15 | 16 | 18 | 19 | 21 | 22 | 28 | 34 | 35 | 45 | 48 | 49 | 51 | 59 | 63 | 72 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.60e-04 | non-degenerate |
| `TimesFM3_ft` | 6.26e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.82e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.54e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (7 numbers) 02, 09, 10, 16, 19, 35, 51
- **≥3/4 models**: (13 numbers) 02, 09, 10, 16, 17, 19, 21, 28, 35, 51, 56, 63, 72
- **≥2/4 models**: (23 numbers) 02, 09, 10, 12, 15, 16, 17, 18, 19, 21, 27, 28, 35, 44, 45, 48, 49, 51, 56, 63, 72, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
