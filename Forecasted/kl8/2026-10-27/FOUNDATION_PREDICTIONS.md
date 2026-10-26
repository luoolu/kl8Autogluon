# KL8 TimesFM 3.0 Predictions — 2026-10-27

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2106 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 09 | 13 | 15 | 17 | 19 | 27 | 33 | 38 | 41 | 44 | 48 | 49 | 50 | 52 | 61 | 69 | 72 | 75 | 76 | 78 |
| **TimesFM3_ft** | 07 | 08 | 12 | 18 | 25 | 27 | 29 | 37 | 40 | 41 | 44 | 50 | 53 | 56 | 58 | 61 | 66 | 69 | 70 | 78 |
| **TimesFM3_mv_zeroshot** | 01 | 05 | 12 | 14 | 16 | 19 | 20 | 23 | 26 | 31 | 39 | 40 | 53 | 58 | 62 | 66 | 70 | 71 | 73 | 78 |
| **TimesFM3_mv_ft** | 01 | 05 | 14 | 16 | 19 | 21 | 29 | 31 | 40 | 42 | 43 | 48 | 49 | 53 | 60 | 61 | 70 | 71 | 73 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.41e-05 | non-degenerate |
| `TimesFM3_ft` | 8.94e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 1.42e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 7.81e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (1 numbers) 78
- **≥3/4 models**: (6 numbers) 19, 40, 53, 61, 70, 78
- **≥2/4 models**: (24 numbers) 01, 05, 12, 14, 16, 19, 27, 29, 31, 40, 41, 44, 48, 49, 50, 53, 58, 61, 66, 69, 70, 71, 73, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
