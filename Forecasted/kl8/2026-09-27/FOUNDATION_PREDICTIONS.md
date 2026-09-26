# KL8 TimesFM 3.0 Predictions — 2026-09-27

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2080 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 11 | 14 | 15 | 18 | 19 | 21 | 28 | 37 | 43 | 44 | 48 | 50 | 54 | 68 | 69 | 71 | 72 | 74 | 77 |
| **TimesFM3_ft** | 03 | 11 | 12 | 14 | 15 | 21 | 28 | 30 | 37 | 44 | 48 | 50 | 54 | 68 | 69 | 72 | 73 | 74 | 77 | 78 |
| **TimesFM3_mv_zeroshot** | 06 | 09 | 10 | 14 | 15 | 20 | 27 | 31 | 32 | 35 | 44 | 50 | 51 | 57 | 58 | 69 | 71 | 72 | 74 | 78 |
| **TimesFM3_mv_ft** | 03 | 06 | 08 | 10 | 15 | 27 | 31 | 35 | 38 | 44 | 50 | 51 | 53 | 57 | 65 | 66 | 69 | 71 | 72 | 74 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.17e-05 | non-degenerate |
| `TimesFM3_ft` | 1.07e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 7.06e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.88e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 15, 44, 50, 69, 72, 74
- **≥3/4 models**: (9 numbers) 03, 14, 15, 44, 50, 69, 71, 72, 74
- **≥2/4 models**: (25 numbers) 03, 06, 10, 11, 14, 15, 21, 27, 28, 31, 35, 37, 44, 48, 50, 51, 54, 57, 68, 69, 71, 72, 74, 77, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
