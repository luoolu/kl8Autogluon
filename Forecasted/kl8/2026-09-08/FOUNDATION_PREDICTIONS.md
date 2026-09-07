# KL8 TimesFM 3.0 Predictions — 2026-09-08

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2061 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 07 | 08 | 13 | 15 | 19 | 21 | 24 | 26 | 27 | 28 | 34 | 50 | 53 | 55 | 71 | 72 | 74 | 75 | 76 |
| **TimesFM3_ft** | 03 | 07 | 08 | 13 | 19 | 21 | 26 | 27 | 28 | 32 | 37 | 51 | 55 | 64 | 66 | 71 | 73 | 74 | 75 | 76 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 14 | 19 | 21 | 26 | 27 | 29 | 37 | 41 | 45 | 47 | 51 | 54 | 57 | 59 | 64 | 65 | 73 | 77 |
| **TimesFM3_mv_ft** | 02 | 03 | 07 | 14 | 19 | 21 | 27 | 29 | 37 | 45 | 47 | 51 | 53 | 54 | 57 | 59 | 64 | 65 | 77 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.75e-05 | non-degenerate |
| `TimesFM3_ft` | 1.19e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 3.99e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 3.39e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 07, 19, 21, 27
- **≥3/4 models**: (9 numbers) 03, 07, 19, 21, 26, 27, 37, 51, 64
- **≥2/4 models**: (29 numbers) 02, 03, 07, 08, 13, 14, 19, 21, 26, 27, 28, 29, 37, 45, 47, 51, 53, 54, 55, 57, 59, 64, 65, 71, 73, 74, 75, 76, 77


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
