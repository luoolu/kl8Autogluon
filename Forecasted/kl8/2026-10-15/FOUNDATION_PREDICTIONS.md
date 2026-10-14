# KL8 TimesFM 3.0 Predictions — 2026-10-15

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2094 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 08 | 11 | 13 | 15 | 16 | 19 | 20 | 26 | 27 | 48 | 51 | 53 | 57 | 60 | 64 | 66 | 68 | 76 | 80 |
| **TimesFM3_ft** | 08 | 09 | 11 | 12 | 14 | 19 | 20 | 24 | 27 | 33 | 35 | 38 | 41 | 51 | 52 | 57 | 64 | 67 | 70 | 76 |
| **TimesFM3_mv_zeroshot** | 06 | 07 | 08 | 11 | 14 | 37 | 39 | 43 | 48 | 49 | 50 | 51 | 57 | 62 | 66 | 75 | 76 | 77 | 79 | 80 |
| **TimesFM3_mv_ft** | 06 | 11 | 12 | 15 | 31 | 33 | 37 | 39 | 43 | 44 | 45 | 48 | 50 | 51 | 57 | 70 | 75 | 76 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.59e-05 | non-degenerate |
| `TimesFM3_ft` | 6.66e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 9.35e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 7.95e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 11, 51, 57, 76
- **≥3/4 models**: (8 numbers) 06, 08, 11, 48, 51, 57, 76, 80
- **≥2/4 models**: (24 numbers) 06, 08, 11, 12, 14, 15, 19, 20, 27, 33, 37, 39, 43, 48, 50, 51, 57, 64, 66, 70, 75, 76, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
