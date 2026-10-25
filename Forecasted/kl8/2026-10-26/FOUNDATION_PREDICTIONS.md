# KL8 TimesFM 3.0 Predictions — 2026-10-26

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2105 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 07 | 08 | 12 | 14 | 16 | 19 | 20 | 23 | 26 | 33 | 34 | 41 | 48 | 49 | 53 | 63 | 68 | 71 | 74 | 76 |
| **TimesFM3_ft** | 03 | 07 | 08 | 09 | 11 | 14 | 16 | 19 | 23 | 27 | 33 | 34 | 36 | 41 | 48 | 53 | 68 | 69 | 74 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 19 | 20 | 21 | 22 | 23 | 40 | 41 | 44 | 48 | 51 | 56 | 58 | 61 | 66 | 68 | 72 | 75 | 78 | 79 |
| **TimesFM3_mv_ft** | 02 | 10 | 19 | 23 | 24 | 31 | 40 | 41 | 43 | 44 | 48 | 51 | 58 | 61 | 65 | 66 | 72 | 75 | 78 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.23e-05 | non-degenerate |
| `TimesFM3_ft` | 7.18e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.31e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.10e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 19, 23, 41, 48
- **≥3/4 models**: (5 numbers) 19, 23, 41, 48, 68
- **≥2/4 models**: (25 numbers) 02, 07, 08, 14, 16, 19, 20, 23, 33, 34, 40, 41, 44, 48, 51, 53, 58, 61, 66, 68, 72, 74, 75, 78, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
