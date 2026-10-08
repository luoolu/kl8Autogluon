# KL8 TimesFM 3.0 Predictions — 2026-10-09

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2088 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 05 | 06 | 07 | 10 | 11 | 14 | 21 | 31 | 38 | 39 | 45 | 47 | 50 | 52 | 53 | 54 | 55 | 57 | 71 | 78 |
| **TimesFM3_ft** | 09 | 11 | 14 | 20 | 21 | 22 | 27 | 31 | 35 | 36 | 38 | 41 | 44 | 45 | 50 | 52 | 54 | 60 | 64 | 78 |
| **TimesFM3_mv_zeroshot** | 03 | 15 | 16 | 19 | 21 | 22 | 23 | 28 | 31 | 33 | 35 | 38 | 54 | 60 | 63 | 66 | 71 | 72 | 74 | 78 |
| **TimesFM3_mv_ft** | 01 | 15 | 16 | 19 | 21 | 23 | 28 | 31 | 33 | 35 | 38 | 53 | 54 | 60 | 63 | 66 | 71 | 72 | 74 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.10e-05 | non-degenerate |
| `TimesFM3_ft` | 9.30e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.68e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.69e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 21, 31, 38, 54, 78
- **≥3/4 models**: (8 numbers) 21, 31, 35, 38, 54, 60, 71, 78
- **≥2/4 models**: (25 numbers) 11, 14, 15, 16, 19, 21, 22, 23, 28, 31, 33, 35, 38, 45, 50, 52, 53, 54, 60, 63, 66, 71, 72, 74, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
