# KL8 TimesFM 3.0 Predictions — 2026-09-03

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2056 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 08 | 14 | 19 | 20 | 21 | 32 | 36 | 38 | 49 | 50 | 51 | 54 | 60 | 63 | 68 | 72 | 74 | 75 | 77 |
| **TimesFM3_ft** | 06 | 10 | 14 | 19 | 20 | 21 | 32 | 36 | 44 | 50 | 51 | 54 | 60 | 62 | 68 | 72 | 74 | 75 | 77 | 80 |
| **TimesFM3_mv_zeroshot** | 03 | 09 | 20 | 27 | 30 | 33 | 36 | 42 | 44 | 45 | 52 | 55 | 57 | 67 | 69 | 71 | 74 | 75 | 77 | 78 |
| **TimesFM3_mv_ft** | 10 | 19 | 20 | 27 | 30 | 33 | 36 | 42 | 44 | 45 | 49 | 50 | 52 | 55 | 62 | 67 | 69 | 71 | 74 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.47e-05 | non-degenerate |
| `TimesFM3_ft` | 1.38e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 3.97e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.34e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 20, 36, 74
- **≥3/4 models**: (8 numbers) 19, 20, 36, 44, 50, 74, 75, 77
- **≥2/4 models**: (31 numbers) 06, 10, 14, 19, 20, 21, 27, 30, 32, 33, 36, 42, 44, 45, 49, 50, 51, 52, 54, 55, 60, 62, 67, 68, 69, 71, 72, 74, 75, 77, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
