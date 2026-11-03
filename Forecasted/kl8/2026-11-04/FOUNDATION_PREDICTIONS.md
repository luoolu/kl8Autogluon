# KL8 TimesFM 3.0 Predictions — 2026-11-04

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2114 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 07 | 08 | 12 | 13 | 16 | 18 | 28 | 30 | 32 | 33 | 43 | 47 | 50 | 53 | 62 | 63 | 69 | 71 | 76 |
| **TimesFM3_ft** | 03 | 09 | 11 | 16 | 19 | 25 | 26 | 28 | 30 | 33 | 36 | 43 | 47 | 52 | 53 | 57 | 62 | 66 | 70 | 71 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 05 | 11 | 12 | 19 | 26 | 37 | 43 | 45 | 54 | 59 | 62 | 64 | 66 | 68 | 71 | 72 | 75 | 79 |
| **TimesFM3_mv_ft** | 01 | 05 | 11 | 19 | 26 | 28 | 37 | 42 | 43 | 44 | 45 | 59 | 61 | 62 | 64 | 68 | 71 | 72 | 75 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.03e-05 | non-degenerate |
| `TimesFM3_ft` | 6.54e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.95e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.16e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 43, 62, 71
- **≥3/4 models**: (8 numbers) 03, 11, 19, 26, 28, 43, 62, 71
- **≥2/4 models**: (24 numbers) 03, 05, 11, 12, 16, 19, 26, 28, 30, 33, 37, 43, 45, 47, 53, 59, 62, 64, 66, 68, 71, 72, 75, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
