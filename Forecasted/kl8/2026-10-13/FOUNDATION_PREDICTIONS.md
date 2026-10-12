# KL8 TimesFM 3.0 Predictions — 2026-10-13

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2092 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 16 | 19 | 20 | 26 | 28 | 32 | 39 | 41 | 44 | 45 | 54 | 57 | 59 | 60 | 66 | 72 | 74 | 76 | 77 | 80 |
| **TimesFM3_ft** | 20 | 22 | 26 | 32 | 34 | 38 | 41 | 44 | 45 | 47 | 48 | 50 | 54 | 59 | 63 | 64 | 72 | 76 | 77 | 78 |
| **TimesFM3_mv_zeroshot** | 05 | 11 | 15 | 23 | 27 | 32 | 37 | 44 | 45 | 46 | 49 | 55 | 62 | 66 | 68 | 71 | 72 | 75 | 77 | 80 |
| **TimesFM3_mv_ft** | 01 | 05 | 11 | 15 | 22 | 23 | 27 | 32 | 37 | 44 | 45 | 46 | 51 | 55 | 62 | 65 | 68 | 71 | 75 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.43e-05 | non-degenerate |
| `TimesFM3_ft` | 6.41e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 3.54e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 3.06e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 32, 44, 45
- **≥3/4 models**: (6 numbers) 32, 44, 45, 72, 77, 80
- **≥2/4 models**: (26 numbers) 05, 11, 15, 20, 22, 23, 26, 27, 32, 37, 41, 44, 45, 46, 54, 55, 59, 62, 66, 68, 71, 72, 75, 76, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
