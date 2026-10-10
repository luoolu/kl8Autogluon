# KL8 TimesFM 3.0 Predictions — 2026-10-11

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2090 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 06 | 07 | 09 | 10 | 20 | 35 | 36 | 37 | 39 | 41 | 43 | 47 | 57 | 65 | 71 | 73 | 74 | 77 | 80 |
| **TimesFM3_ft** | 02 | 07 | 12 | 16 | 25 | 26 | 27 | 28 | 33 | 35 | 36 | 37 | 38 | 50 | 54 | 57 | 64 | 70 | 73 | 74 |
| **TimesFM3_mv_zeroshot** | 05 | 06 | 09 | 16 | 31 | 32 | 34 | 35 | 39 | 44 | 47 | 52 | 56 | 57 | 63 | 65 | 72 | 73 | 74 | 79 |
| **TimesFM3_mv_ft** | 05 | 06 | 09 | 12 | 28 | 31 | 34 | 44 | 47 | 51 | 52 | 56 | 57 | 61 | 63 | 65 | 72 | 73 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.24e-05 | non-degenerate |
| `TimesFM3_ft` | 5.83e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.44e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.80e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (2 numbers) 57, 73
- **≥3/4 models**: (8 numbers) 06, 09, 35, 47, 57, 65, 73, 74
- **≥2/4 models**: (26 numbers) 02, 05, 06, 07, 09, 12, 16, 28, 31, 34, 35, 36, 37, 39, 44, 47, 52, 56, 57, 63, 65, 72, 73, 74, 79, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
