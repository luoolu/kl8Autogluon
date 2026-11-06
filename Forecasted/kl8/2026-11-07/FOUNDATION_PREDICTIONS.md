# KL8 TimesFM 3.0 Predictions — 2026-11-07

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2117 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: trained `lora_2026296` on 2117 draws



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 03 | 07 | 09 | 11 | 12 | 21 | 25 | 26 | 27 | 35 | 39 | 41 | 43 | 44 | 50 | 61 | 62 | 72 | 73 |
| **TimesFM3_ft** | 02 | 03 | 07 | 08 | 09 | 11 | 23 | 25 | 26 | 27 | 41 | 43 | 44 | 50 | 51 | 58 | 62 | 72 | 73 | 76 |
| **TimesFM3_mv_zeroshot** | 03 | 11 | 14 | 16 | 21 | 23 | 27 | 29 | 35 | 37 | 39 | 41 | 43 | 51 | 58 | 62 | 66 | 69 | 76 | 80 |
| **TimesFM3_mv_ft** | 03 | 11 | 14 | 16 | 21 | 23 | 27 | 35 | 37 | 39 | 41 | 43 | 51 | 62 | 66 | 69 | 75 | 76 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.15e-04 | non-degenerate |
| `TimesFM3_ft` | 7.74e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.89e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.81e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 03, 11, 27, 41, 43, 62
- **≥3/4 models**: (12 numbers) 03, 11, 21, 23, 27, 35, 39, 41, 43, 51, 62, 76
- **≥2/4 models**: (28 numbers) 02, 03, 07, 09, 11, 14, 16, 21, 23, 25, 26, 27, 35, 37, 39, 41, 43, 44, 50, 51, 58, 62, 66, 69, 72, 73, 76, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
