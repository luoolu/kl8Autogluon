# KL8 TimesFM 3.0 Predictions — 2026-10-24

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2103 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 07 | 08 | 13 | 19 | 21 | 30 | 37 | 39 | 44 | 50 | 58 | 60 | 63 | 64 | 65 | 71 | 75 | 76 | 80 |
| **TimesFM3_ft** | 08 | 09 | 13 | 21 | 23 | 24 | 32 | 34 | 36 | 37 | 41 | 43 | 44 | 47 | 50 | 64 | 75 | 76 | 78 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 07 | 08 | 11 | 14 | 19 | 20 | 23 | 34 | 39 | 41 | 44 | 56 | 58 | 59 | 64 | 65 | 66 | 71 | 75 |
| **TimesFM3_mv_ft** | 01 | 07 | 08 | 09 | 11 | 14 | 19 | 22 | 23 | 39 | 40 | 41 | 47 | 56 | 58 | 59 | 64 | 66 | 71 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 8.56e-06 | non-degenerate |
| `TimesFM3_ft` | 5.78e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 7.39e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 6.11e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 08, 64, 75
- **≥3/4 models**: (11 numbers) 07, 08, 19, 23, 39, 41, 44, 58, 64, 71, 75
- **≥2/4 models**: (27 numbers) 01, 07, 08, 09, 11, 13, 14, 19, 21, 23, 34, 37, 39, 41, 44, 47, 50, 56, 58, 59, 64, 65, 66, 71, 75, 76, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
