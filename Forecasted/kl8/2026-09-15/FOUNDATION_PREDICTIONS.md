# KL8 TimesFM 3.0 Predictions — 2026-09-15

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2068 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 01 | 06 | 14 | 27 | 28 | 32 | 34 | 41 | 43 | 45 | 46 | 50 | 51 | 55 | 68 | 73 | 74 | 75 | 76 | 77 |
| **TimesFM3_ft** | 10 | 14 | 21 | 27 | 28 | 29 | 32 | 33 | 34 | 35 | 39 | 41 | 43 | 46 | 50 | 51 | 55 | 71 | 73 | 77 |
| **TimesFM3_mv_zeroshot** | 06 | 07 | 14 | 18 | 25 | 27 | 32 | 35 | 43 | 46 | 47 | 50 | 53 | 55 | 57 | 58 | 74 | 76 | 77 | 78 |
| **TimesFM3_mv_ft** | 06 | 07 | 18 | 21 | 25 | 27 | 29 | 32 | 35 | 36 | 43 | 47 | 50 | 53 | 55 | 57 | 58 | 74 | 77 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.63e-05 | non-degenerate |
| `TimesFM3_ft` | 9.01e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 8.88e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 8.15e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 27, 32, 43, 50, 55, 77
- **≥3/4 models**: (11 numbers) 06, 14, 27, 32, 35, 43, 46, 50, 55, 74, 77
- **≥2/4 models**: (27 numbers) 06, 07, 14, 18, 21, 25, 27, 28, 29, 32, 34, 35, 41, 43, 46, 47, 50, 51, 53, 55, 57, 58, 73, 74, 76, 77, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
