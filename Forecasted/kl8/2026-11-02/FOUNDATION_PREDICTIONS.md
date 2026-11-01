# KL8 TimesFM 3.0 Predictions — 2026-11-02

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2112 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 06 | 10 | 12 | 14 | 15 | 19 | 24 | 28 | 30 | 38 | 39 | 50 | 55 | 62 | 66 | 68 | 71 | 76 | 78 |
| **TimesFM3_ft** | 03 | 14 | 15 | 17 | 18 | 19 | 22 | 24 | 31 | 35 | 36 | 40 | 50 | 56 | 58 | 59 | 64 | 66 | 77 | 78 |
| **TimesFM3_mv_zeroshot** | 01 | 03 | 05 | 07 | 12 | 14 | 17 | 22 | 23 | 39 | 47 | 50 | 56 | 59 | 66 | 67 | 69 | 71 | 75 | 78 |
| **TimesFM3_mv_ft** | 01 | 03 | 05 | 07 | 14 | 17 | 22 | 23 | 36 | 39 | 40 | 47 | 50 | 56 | 59 | 66 | 67 | 71 | 75 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.26e-05 | non-degenerate |
| `TimesFM3_ft` | 5.80e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.63e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.99e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 03, 14, 50, 66, 78
- **≥3/4 models**: (11 numbers) 03, 14, 17, 22, 39, 50, 56, 59, 66, 71, 78
- **≥2/4 models**: (24 numbers) 01, 03, 05, 07, 12, 14, 15, 17, 19, 22, 23, 24, 36, 39, 40, 47, 50, 56, 59, 66, 67, 71, 75, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
