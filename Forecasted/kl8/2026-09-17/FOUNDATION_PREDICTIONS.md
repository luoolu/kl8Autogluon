# KL8 TimesFM 3.0 Predictions — 2026-09-17

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2070 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 06 | 16 | 18 | 20 | 32 | 34 | 38 | 39 | 50 | 53 | 54 | 63 | 66 | 68 | 71 | 72 | 73 | 74 | 77 |
| **TimesFM3_ft** | 03 | 10 | 11 | 20 | 21 | 28 | 32 | 34 | 39 | 41 | 50 | 53 | 54 | 63 | 66 | 68 | 71 | 73 | 74 | 77 |
| **TimesFM3_mv_zeroshot** | 06 | 13 | 23 | 27 | 29 | 30 | 31 | 42 | 45 | 47 | 53 | 55 | 58 | 64 | 69 | 71 | 72 | 73 | 74 | 79 |
| **TimesFM3_mv_ft** | 06 | 13 | 20 | 23 | 27 | 29 | 30 | 35 | 42 | 45 | 47 | 53 | 55 | 64 | 69 | 71 | 72 | 73 | 74 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.57e-05 | non-degenerate |
| `TimesFM3_ft` | 1.21e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 1.15e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 1.19e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 53, 71, 73, 74
- **≥3/4 models**: (7 numbers) 06, 20, 53, 71, 72, 73, 74
- **≥2/4 models**: (29 numbers) 03, 06, 13, 20, 23, 27, 29, 30, 32, 34, 39, 42, 45, 47, 50, 53, 54, 55, 63, 64, 66, 68, 69, 71, 72, 73, 74, 77, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
