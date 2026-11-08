# KL8 TimesFM 3.0 Predictions — 2026-11-09

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2119 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 10 | 11 | 16 | 17 | 25 | 27 | 32 | 33 | 35 | 41 | 43 | 44 | 58 | 62 | 66 | 72 | 73 |
| **TimesFM3_ft** | 02 | 06 | 07 | 09 | 10 | 11 | 27 | 32 | 33 | 39 | 42 | 43 | 44 | 45 | 47 | 58 | 62 | 72 | 73 | 74 |
| **TimesFM3_mv_zeroshot** | 07 | 25 | 27 | 33 | 34 | 35 | 37 | 39 | 41 | 44 | 45 | 47 | 54 | 56 | 63 | 68 | 69 | 73 | 74 | 80 |
| **TimesFM3_mv_ft** | 07 | 23 | 25 | 33 | 34 | 39 | 44 | 45 | 47 | 51 | 54 | 56 | 63 | 68 | 69 | 73 | 74 | 76 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.90e-04 | non-degenerate |
| `TimesFM3_ft` | 7.29e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.56e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 2.84e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 07, 33, 44, 73
- **≥3/4 models**: (10 numbers) 07, 25, 27, 33, 39, 44, 45, 47, 73, 74
- **≥2/4 models**: (28 numbers) 02, 07, 09, 10, 11, 25, 27, 32, 33, 34, 35, 39, 41, 43, 44, 45, 47, 54, 56, 58, 62, 63, 68, 69, 72, 73, 74, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
