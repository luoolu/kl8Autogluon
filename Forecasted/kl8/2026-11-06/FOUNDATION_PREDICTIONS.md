# KL8 TimesFM 3.0 Predictions — 2026-11-06

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2116 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 10 | 12 | 13 | 16 | 17 | 19 | 21 | 25 | 26 | 34 | 39 | 43 | 50 | 54 | 58 | 59 | 62 | 63 | 75 | 76 |
| **TimesFM3_ft** | 07 | 12 | 15 | 16 | 17 | 21 | 25 | 26 | 32 | 33 | 40 | 44 | 47 | 50 | 59 | 62 | 67 | 71 | 72 | 75 |
| **TimesFM3_mv_zeroshot** | 03 | 10 | 21 | 25 | 27 | 29 | 31 | 33 | 37 | 44 | 45 | 48 | 50 | 52 | 53 | 63 | 64 | 69 | 71 | 75 |
| **TimesFM3_mv_ft** | 06 | 15 | 19 | 21 | 25 | 29 | 31 | 33 | 37 | 39 | 44 | 45 | 46 | 48 | 50 | 53 | 63 | 64 | 71 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.39e-05 | non-degenerate |
| `TimesFM3_ft` | 6.43e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.00e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.63e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 21, 25, 50, 75
- **≥3/4 models**: (8 numbers) 21, 25, 33, 44, 50, 63, 71, 75
- **≥2/4 models**: (25 numbers) 10, 12, 15, 16, 17, 19, 21, 25, 26, 29, 31, 33, 37, 39, 44, 45, 48, 50, 53, 59, 62, 63, 64, 71, 75


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
