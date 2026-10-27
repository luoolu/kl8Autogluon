# KL8 TimesFM 3.0 Predictions — 2026-10-28

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2107 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 07 | 09 | 10 | 13 | 14 | 20 | 21 | 26 | 27 | 43 | 44 | 50 | 53 | 56 | 61 | 62 | 71 | 76 | 80 |
| **TimesFM3_ft** | 03 | 07 | 08 | 09 | 13 | 17 | 27 | 37 | 41 | 44 | 47 | 50 | 51 | 53 | 56 | 69 | 71 | 72 | 78 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 03 | 06 | 09 | 12 | 17 | 19 | 21 | 37 | 48 | 51 | 53 | 56 | 57 | 61 | 65 | 66 | 73 | 78 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 06 | 09 | 11 | 17 | 19 | 21 | 33 | 37 | 47 | 48 | 51 | 56 | 61 | 66 | 67 | 73 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.06e-05 | non-degenerate |
| `TimesFM3_ft` | 7.38e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.47e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.80e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 03, 09, 56
- **≥3/4 models**: (10 numbers) 03, 09, 17, 21, 37, 51, 53, 56, 61, 78
- **≥2/4 models**: (25 numbers) 01, 02, 03, 06, 07, 09, 13, 17, 19, 21, 27, 37, 44, 47, 48, 50, 51, 53, 56, 61, 66, 71, 73, 78, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
