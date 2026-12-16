# KL8 TimesFM 3.0 Predictions — 2026-12-17

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2157 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 05 | 07 | 08 | 09 | 11 | 14 | 17 | 25 | 27 | 33 | 35 | 42 | 44 | 50 | 51 | 53 | 57 | 73 | 77 |
| **TimesFM3_ft** | 08 | 09 | 10 | 11 | 13 | 14 | 17 | 27 | 32 | 35 | 42 | 44 | 50 | 57 | 58 | 59 | 63 | 66 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 06 | 07 | 09 | 11 | 12 | 14 | 17 | 18 | 21 | 27 | 35 | 42 | 44 | 50 | 51 | 58 | 66 | 69 | 77 |
| **TimesFM3_mv_ft** | 02 | 06 | 07 | 09 | 11 | 14 | 17 | 18 | 21 | 26 | 27 | 35 | 41 | 42 | 44 | 51 | 52 | 66 | 69 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.99e-04 | non-degenerate |
| `TimesFM3_ft` | 7.64e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 7.23e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.83e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (9 numbers) 09, 11, 14, 17, 27, 35, 42, 44, 77
- **≥3/4 models**: (14 numbers) 02, 07, 09, 11, 14, 17, 27, 35, 42, 44, 50, 51, 66, 77
- **≥2/4 models**: (21 numbers) 02, 06, 07, 08, 09, 11, 14, 17, 18, 21, 27, 35, 42, 44, 50, 51, 57, 58, 66, 69, 77


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
