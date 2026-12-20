# KL8 TimesFM 3.0 Predictions — 2026-12-21

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2161 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 05 | 07 | 09 | 11 | 12 | 14 | 17 | 25 | 27 | 33 | 35 | 44 | 48 | 53 | 56 | 57 | 73 | 77 |
| **TimesFM3_ft** | 02 | 04 | 05 | 09 | 14 | 16 | 17 | 25 | 27 | 33 | 35 | 44 | 45 | 48 | 51 | 57 | 58 | 73 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 04 | 05 | 06 | 08 | 09 | 14 | 17 | 19 | 21 | 25 | 33 | 35 | 39 | 44 | 49 | 60 | 73 | 77 | 80 |
| **TimesFM3_mv_ft** | 02 | 04 | 05 | 09 | 10 | 14 | 17 | 19 | 21 | 25 | 35 | 39 | 44 | 49 | 60 | 62 | 72 | 73 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 4.77e-04 | non-degenerate |
| `TimesFM3_ft` | 1.24e-04 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 7.78e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.90e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (11 numbers) 02, 04, 05, 09, 14, 17, 25, 35, 44, 73, 77
- **≥3/4 models**: (12 numbers) 02, 04, 05, 09, 14, 17, 25, 33, 35, 44, 73, 77
- **≥2/4 models**: (21 numbers) 02, 04, 05, 09, 14, 17, 19, 21, 25, 27, 33, 35, 39, 44, 48, 49, 57, 60, 73, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
