# KL8 TimesFM 3.0 Predictions — 2026-10-08

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2087 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 06 | 09 | 10 | 12 | 13 | 21 | 26 | 28 | 41 | 44 | 50 | 51 | 61 | 63 | 71 | 73 | 75 | 76 | 77 |
| **TimesFM3_ft** | 04 | 09 | 11 | 12 | 21 | 27 | 31 | 32 | 36 | 42 | 50 | 51 | 52 | 53 | 56 | 62 | 63 | 66 | 73 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 11 | 12 | 16 | 21 | 23 | 24 | 26 | 28 | 31 | 33 | 39 | 46 | 47 | 50 | 51 | 55 | 76 | 77 | 78 |
| **TimesFM3_mv_ft** | 01 | 12 | 16 | 21 | 24 | 26 | 31 | 33 | 36 | 38 | 39 | 47 | 50 | 51 | 55 | 67 | 76 | 77 | 78 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.58e-05 | non-degenerate |
| `TimesFM3_ft` | 9.79e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.37e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 9.40e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 12, 21, 50, 51, 77
- **≥3/4 models**: (8 numbers) 12, 21, 26, 31, 50, 51, 76, 77
- **≥2/4 models**: (22 numbers) 01, 09, 11, 12, 16, 21, 24, 26, 28, 31, 33, 36, 39, 47, 50, 51, 55, 63, 73, 76, 77, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
