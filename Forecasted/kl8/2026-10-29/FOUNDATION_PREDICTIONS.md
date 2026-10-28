# KL8 TimesFM 3.0 Predictions — 2026-10-29

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2108 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 01 | 09 | 12 | 16 | 18 | 20 | 33 | 37 | 39 | 43 | 53 | 56 | 58 | 62 | 63 | 68 | 71 | 74 | 75 | 76 |
| **TimesFM3_ft** | 05 | 09 | 16 | 18 | 20 | 25 | 41 | 49 | 50 | 56 | 58 | 62 | 68 | 69 | 71 | 74 | 75 | 76 | 78 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 08 | 09 | 11 | 15 | 16 | 31 | 32 | 48 | 50 | 58 | 60 | 61 | 62 | 68 | 72 | 73 | 74 | 78 |
| **TimesFM3_mv_ft** | 01 | 02 | 08 | 11 | 12 | 16 | 23 | 31 | 32 | 33 | 46 | 47 | 48 | 60 | 61 | 62 | 68 | 72 | 73 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.76e-05 | non-degenerate |
| `TimesFM3_ft` | 6.14e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.60e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 6.22e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 16, 62, 68
- **≥3/4 models**: (7 numbers) 09, 16, 58, 62, 68, 74, 78
- **≥2/4 models**: (27 numbers) 01, 02, 08, 09, 11, 12, 16, 18, 20, 31, 32, 33, 48, 50, 56, 58, 60, 61, 62, 68, 71, 72, 73, 74, 75, 76, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
