# KL8 TimesFM 3.0 Predictions — 2026-09-07

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2060 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 09 | 17 | 19 | 20 | 21 | 25 | 27 | 47 | 50 | 55 | 57 | 60 | 64 | 66 | 68 | 71 | 72 | 73 | 74 | 75 |
| **TimesFM3_ft** | 10 | 17 | 19 | 20 | 21 | 27 | 32 | 37 | 41 | 46 | 47 | 50 | 51 | 55 | 64 | 66 | 68 | 72 | 73 | 76 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 07 | 10 | 12 | 13 | 17 | 19 | 23 | 29 | 41 | 44 | 51 | 52 | 53 | 57 | 58 | 64 | 71 | 73 |
| **TimesFM3_mv_ft** | 02 | 05 | 07 | 10 | 11 | 13 | 17 | 23 | 29 | 41 | 44 | 51 | 52 | 53 | 57 | 58 | 59 | 64 | 71 | 73 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.59e-05 | non-degenerate |
| `TimesFM3_ft` | 1.57e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.21e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.74e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 17, 64, 73
- **≥3/4 models**: (9 numbers) 10, 17, 19, 41, 51, 57, 64, 71, 73
- **≥2/4 models**: (28 numbers) 02, 05, 07, 10, 13, 17, 19, 20, 21, 23, 27, 29, 41, 44, 47, 50, 51, 52, 53, 55, 57, 58, 64, 66, 68, 71, 72, 73


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
