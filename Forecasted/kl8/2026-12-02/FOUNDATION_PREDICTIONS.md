# KL8 TimesFM 3.0 Predictions — 2026-12-02

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2142 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 07 | 09 | 11 | 12 | 14 | 17 | 25 | 33 | 35 | 44 | 49 | 53 | 56 | 62 | 66 | 69 | 71 | 73 | 77 | 78 |
| **TimesFM3_ft** | 07 | 09 | 10 | 12 | 14 | 16 | 17 | 25 | 26 | 33 | 35 | 44 | 48 | 49 | 53 | 62 | 66 | 69 | 73 | 78 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 13 | 19 | 20 | 21 | 23 | 27 | 33 | 34 | 35 | 41 | 44 | 49 | 53 | 56 | 64 | 66 | 69 | 78 |
| **TimesFM3_mv_ft** | 02 | 13 | 19 | 21 | 23 | 27 | 33 | 34 | 35 | 41 | 44 | 45 | 49 | 50 | 53 | 62 | 64 | 66 | 69 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.43e-04 | non-degenerate |
| `TimesFM3_ft` | 1.39e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.82e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.58e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (8 numbers) 33, 35, 44, 49, 53, 66, 69, 78
- **≥3/4 models**: (10 numbers) 07, 33, 35, 44, 49, 53, 62, 66, 69, 78
- **≥2/4 models**: (26 numbers) 02, 07, 09, 12, 13, 14, 17, 19, 21, 23, 25, 27, 33, 34, 35, 41, 44, 49, 53, 56, 62, 64, 66, 69, 73, 78


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
