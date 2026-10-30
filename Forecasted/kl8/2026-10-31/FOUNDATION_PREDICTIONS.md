# KL8 TimesFM 3.0 Predictions — 2026-10-31

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2110 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 08 | 10 | 12 | 17 | 20 | 26 | 32 | 37 | 43 | 47 | 48 | 51 | 53 | 55 | 58 | 59 | 68 | 71 | 73 | 74 |
| **TimesFM3_ft** | 02 | 04 | 05 | 10 | 12 | 13 | 14 | 17 | 38 | 43 | 47 | 53 | 56 | 59 | 66 | 67 | 68 | 73 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 03 | 12 | 13 | 14 | 15 | 20 | 23 | 33 | 39 | 47 | 50 | 58 | 61 | 66 | 68 | 73 | 74 | 76 |
| **TimesFM3_mv_ft** | 01 | 02 | 03 | 06 | 08 | 13 | 14 | 15 | 23 | 33 | 39 | 47 | 48 | 50 | 61 | 66 | 68 | 73 | 76 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.92e-05 | non-degenerate |
| `TimesFM3_ft` | 8.41e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 7.01e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.89e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 47, 68, 73
- **≥3/4 models**: (9 numbers) 02, 12, 13, 14, 47, 66, 68, 73, 76
- **≥2/4 models**: (27 numbers) 01, 02, 03, 08, 10, 12, 13, 14, 15, 17, 20, 23, 33, 39, 43, 47, 48, 50, 53, 58, 59, 61, 66, 68, 73, 74, 76


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
