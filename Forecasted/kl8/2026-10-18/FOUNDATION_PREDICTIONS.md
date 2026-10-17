# KL8 TimesFM 3.0 Predictions — 2026-10-18

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2097 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 11 | 14 | 28 | 37 | 38 | 44 | 50 | 51 | 52 | 53 | 57 | 59 | 63 | 65 | 66 | 72 | 73 | 77 | 80 |
| **TimesFM3_ft** | 02 | 07 | 11 | 14 | 19 | 27 | 28 | 30 | 31 | 32 | 37 | 38 | 51 | 63 | 64 | 65 | 66 | 67 | 71 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 10 | 16 | 19 | 21 | 37 | 38 | 39 | 49 | 51 | 52 | 56 | 57 | 59 | 62 | 63 | 64 | 65 | 68 |
| **TimesFM3_mv_ft** | 01 | 02 | 10 | 19 | 29 | 31 | 37 | 38 | 46 | 49 | 51 | 52 | 57 | 59 | 63 | 64 | 65 | 66 | 68 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.02e-05 | non-degenerate |
| `TimesFM3_ft` | 9.85e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 1.94e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 8.84e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 37, 38, 51, 63, 65
- **≥3/4 models**: (12 numbers) 02, 19, 37, 38, 51, 52, 57, 59, 63, 64, 65, 66
- **≥2/4 models**: (21 numbers) 01, 02, 10, 11, 14, 19, 28, 31, 37, 38, 49, 51, 52, 57, 59, 63, 64, 65, 66, 68, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
