# KL8 TimesFM 3.0 Predictions — 2026-10-22

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2101 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 01 | 06 | 07 | 09 | 13 | 14 | 20 | 25 | 27 | 30 | 33 | 37 | 38 | 43 | 54 | 63 | 65 | 66 | 68 | 76 |
| **TimesFM3_ft** | 03 | 05 | 07 | 09 | 14 | 19 | 20 | 25 | 27 | 30 | 33 | 37 | 39 | 43 | 62 | 66 | 67 | 69 | 70 | 72 |
| **TimesFM3_mv_zeroshot** | 01 | 05 | 08 | 11 | 12 | 16 | 19 | 22 | 30 | 33 | 39 | 41 | 44 | 50 | 53 | 62 | 63 | 66 | 70 | 73 |
| **TimesFM3_mv_ft** | 01 | 05 | 06 | 09 | 12 | 16 | 18 | 19 | 22 | 30 | 33 | 39 | 43 | 44 | 48 | 50 | 62 | 66 | 70 | 73 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.14e-05 | non-degenerate |
| `TimesFM3_ft` | 7.07e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.50e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 3.86e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 30, 33, 66
- **≥3/4 models**: (11 numbers) 01, 05, 09, 19, 30, 33, 39, 43, 62, 66, 70
- **≥2/4 models**: (25 numbers) 01, 05, 06, 07, 09, 12, 14, 16, 19, 20, 22, 25, 27, 30, 33, 37, 39, 43, 44, 50, 62, 63, 66, 70, 73


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
