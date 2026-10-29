# KL8 TimesFM 3.0 Predictions — 2026-10-30

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2109 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 08 | 13 | 19 | 27 | 32 | 34 | 37 | 39 | 43 | 47 | 53 | 54 | 63 | 66 | 71 | 72 | 73 | 74 | 75 | 77 |
| **TimesFM3_ft** | 05 | 14 | 19 | 27 | 34 | 37 | 39 | 41 | 47 | 50 | 53 | 57 | 63 | 66 | 67 | 70 | 73 | 75 | 77 | 79 |
| **TimesFM3_mv_zeroshot** | 01 | 14 | 15 | 20 | 27 | 33 | 37 | 47 | 51 | 54 | 57 | 61 | 62 | 66 | 67 | 70 | 72 | 73 | 76 | 80 |
| **TimesFM3_mv_ft** | 01 | 14 | 15 | 22 | 27 | 31 | 32 | 37 | 45 | 47 | 48 | 51 | 54 | 57 | 62 | 66 | 70 | 72 | 73 | 76 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 9.83e-06 | non-degenerate |
| `TimesFM3_ft` | 8.14e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.60e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.24e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 27, 37, 47, 66, 73
- **≥3/4 models**: (10 numbers) 14, 27, 37, 47, 54, 57, 66, 70, 72, 73
- **≥2/4 models**: (24 numbers) 01, 14, 15, 19, 27, 32, 34, 37, 39, 47, 51, 53, 54, 57, 62, 63, 66, 67, 70, 72, 73, 75, 76, 77


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
