# KL8 TimesFM 3.0 Predictions — 2026-09-18

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2071 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 05 | 08 | 09 | 19 | 26 | 27 | 30 | 32 | 38 | 43 | 50 | 51 | 57 | 58 | 65 | 66 | 71 | 72 | 74 | 75 |
| **TimesFM3_ft** | 05 | 08 | 10 | 14 | 27 | 30 | 38 | 45 | 50 | 51 | 56 | 57 | 62 | 65 | 66 | 68 | 69 | 71 | 73 | 78 |
| **TimesFM3_mv_zeroshot** | 05 | 06 | 09 | 13 | 20 | 26 | 27 | 30 | 47 | 51 | 57 | 59 | 60 | 61 | 65 | 72 | 74 | 77 | 78 | 79 |
| **TimesFM3_mv_ft** | 05 | 06 | 13 | 20 | 26 | 27 | 30 | 47 | 51 | 59 | 60 | 61 | 64 | 65 | 66 | 72 | 74 | 77 | 78 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.08e-05 | non-degenerate |
| `TimesFM3_ft` | 8.59e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 8.52e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.47e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 05, 27, 30, 51, 65
- **≥3/4 models**: (11 numbers) 05, 26, 27, 30, 51, 57, 65, 66, 72, 74, 78
- **≥2/4 models**: (25 numbers) 05, 06, 08, 09, 13, 20, 26, 27, 30, 38, 47, 50, 51, 57, 59, 60, 61, 65, 66, 71, 72, 74, 77, 78, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
