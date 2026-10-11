# KL8 TimesFM 3.0 Predictions — 2026-10-12

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2091 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 07 | 10 | 13 | 19 | 27 | 28 | 32 | 34 | 41 | 44 | 45 | 52 | 57 | 60 | 66 | 72 | 74 | 76 | 80 |
| **TimesFM3_ft** | 03 | 06 | 07 | 09 | 16 | 25 | 27 | 32 | 33 | 34 | 40 | 41 | 43 | 44 | 57 | 60 | 64 | 66 | 72 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 03 | 05 | 06 | 11 | 13 | 15 | 19 | 21 | 27 | 29 | 33 | 34 | 35 | 43 | 44 | 57 | 60 | 63 | 79 |
| **TimesFM3_mv_ft** | 01 | 03 | 05 | 06 | 11 | 14 | 19 | 27 | 29 | 31 | 33 | 35 | 44 | 51 | 57 | 60 | 63 | 64 | 67 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.70e-05 | non-degenerate |
| `TimesFM3_ft` | 1.02e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.77e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.17e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 03, 27, 44, 57, 60
- **≥3/4 models**: (9 numbers) 03, 06, 19, 27, 33, 34, 44, 57, 60
- **≥2/4 models**: (25 numbers) 01, 03, 05, 06, 07, 11, 13, 19, 27, 29, 32, 33, 34, 35, 41, 43, 44, 57, 60, 63, 64, 66, 72, 79, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
