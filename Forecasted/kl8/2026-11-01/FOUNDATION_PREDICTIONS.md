# KL8 TimesFM 3.0 Predictions — 2026-11-01

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2111 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 01 | 08 | 14 | 21 | 26 | 27 | 30 | 37 | 39 | 50 | 51 | 53 | 54 | 55 | 58 | 59 | 62 | 68 | 76 | 77 |
| **TimesFM3_ft** | 04 | 08 | 21 | 24 | 27 | 29 | 30 | 33 | 37 | 51 | 54 | 56 | 59 | 62 | 67 | 69 | 72 | 76 | 77 | 78 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 04 | 07 | 08 | 11 | 13 | 14 | 15 | 23 | 28 | 32 | 33 | 37 | 47 | 54 | 56 | 58 | 61 | 66 |
| **TimesFM3_mv_ft** | 01 | 02 | 04 | 05 | 07 | 08 | 11 | 13 | 21 | 23 | 27 | 28 | 31 | 32 | 33 | 37 | 47 | 54 | 61 | 66 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.15e-05 | non-degenerate |
| `TimesFM3_ft` | 6.57e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 1.23e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 5.98e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 08, 37, 54
- **≥3/4 models**: (8 numbers) 01, 04, 08, 21, 27, 33, 37, 54
- **≥2/4 models**: (27 numbers) 01, 02, 04, 07, 08, 11, 13, 14, 21, 23, 27, 28, 30, 32, 33, 37, 47, 51, 54, 56, 58, 59, 61, 62, 66, 76, 77


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
