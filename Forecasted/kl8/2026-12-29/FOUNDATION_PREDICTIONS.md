# KL8 TimesFM 3.0 Predictions — 2026-12-29

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2169 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026327` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 04 | 08 | 09 | 10 | 11 | 12 | 17 | 19 | 27 | 28 | 35 | 44 | 53 | 58 | 63 | 65 | 73 | 76 | 77 |
| **TimesFM3_ft** | 04 | 06 | 08 | 09 | 10 | 11 | 12 | 14 | 17 | 27 | 28 | 33 | 35 | 37 | 48 | 58 | 61 | 65 | 74 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 07 | 09 | 12 | 13 | 17 | 20 | 21 | 27 | 31 | 35 | 37 | 53 | 56 | 59 | 61 | 65 | 73 | 80 |
| **TimesFM3_mv_ft** | 01 | 03 | 06 | 09 | 13 | 14 | 17 | 20 | 21 | 27 | 31 | 33 | 37 | 38 | 53 | 56 | 57 | 61 | 65 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 3.49e-04 | non-degenerate |
| `TimesFM3_ft` | 8.48e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.99e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.36e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 09, 17, 27, 65
- **≥3/4 models**: (9 numbers) 09, 12, 17, 27, 35, 37, 53, 61, 65
- **≥2/4 models**: (28 numbers) 02, 03, 04, 06, 08, 09, 10, 11, 12, 13, 14, 17, 20, 21, 27, 28, 31, 33, 35, 37, 53, 56, 58, 61, 65, 73, 77, 80


> **Tracked for the record — no evidence of signal.** The pre-registered E142 verdict (`experiments/e142_timesfm3/`) is NEGATIVE and the later walk-forward replays (E152/E153) likewise found no information beyond chance; these pools still enter the downstream cross-method tracking and rankings, and appearing there is not evidence of signal.
