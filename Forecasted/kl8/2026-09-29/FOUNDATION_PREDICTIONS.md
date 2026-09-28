# KL8 TimesFM 3.0 Predictions — 2026-09-29

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2082 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 07 | 12 | 13 | 14 | 16 | 18 | 19 | 20 | 25 | 26 | 28 | 32 | 35 | 39 | 42 | 66 | 68 | 69 | 71 | 76 |
| **TimesFM3_ft** | 01 | 07 | 12 | 16 | 21 | 25 | 26 | 27 | 28 | 35 | 37 | 42 | 50 | 58 | 66 | 71 | 72 | 73 | 76 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 09 | 12 | 17 | 19 | 20 | 21 | 23 | 28 | 44 | 45 | 48 | 50 | 61 | 66 | 75 | 76 | 77 | 79 |
| **TimesFM3_mv_ft** | 04 | 09 | 12 | 17 | 20 | 21 | 23 | 26 | 28 | 32 | 45 | 48 | 50 | 61 | 62 | 66 | 73 | 75 | 77 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.02e-05 | non-degenerate |
| `TimesFM3_ft` | 9.41e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 2.45e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 1.71e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 12, 28, 66
- **≥3/4 models**: (8 numbers) 12, 20, 21, 26, 28, 50, 66, 76
- **≥2/4 models**: (26 numbers) 07, 09, 12, 16, 17, 19, 20, 21, 23, 25, 26, 28, 32, 35, 42, 45, 48, 50, 61, 66, 71, 73, 75, 76, 77, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
