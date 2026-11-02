# KL8 TimesFM 3.0 Predictions — 2026-11-03

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2113 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 01 | 05 | 06 | 12 | 19 | 21 | 26 | 30 | 33 | 34 | 37 | 43 | 44 | 50 | 53 | 54 | 55 | 68 | 74 | 76 |
| **TimesFM3_ft** | 05 | 11 | 14 | 25 | 26 | 33 | 43 | 47 | 50 | 53 | 55 | 57 | 62 | 64 | 67 | 68 | 70 | 71 | 75 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 10 | 11 | 13 | 14 | 16 | 23 | 37 | 47 | 50 | 53 | 54 | 59 | 60 | 61 | 66 | 67 | 73 | 78 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 04 | 11 | 14 | 16 | 23 | 37 | 47 | 50 | 53 | 54 | 59 | 60 | 61 | 64 | 66 | 67 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.09e-05 | non-degenerate |
| `TimesFM3_ft` | 7.64e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.34e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.80e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (2 numbers) 50, 53
- **≥3/4 models**: (8 numbers) 11, 14, 37, 47, 50, 53, 54, 67
- **≥2/4 models**: (25 numbers) 01, 02, 03, 05, 11, 14, 16, 23, 26, 33, 37, 43, 47, 50, 53, 54, 55, 59, 60, 61, 64, 66, 67, 68, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
