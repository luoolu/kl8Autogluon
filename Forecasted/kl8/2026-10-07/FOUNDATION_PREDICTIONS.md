# KL8 TimesFM 3.0 Predictions — 2026-10-07

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2086 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: trained `lora_2026265` on 2086 draws



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 06 | 09 | 17 | 19 | 20 | 26 | 28 | 41 | 46 | 52 | 54 | 57 | 66 | 67 | 71 | 73 | 76 | 77 | 80 |
| **TimesFM3_ft** | 03 | 09 | 12 | 19 | 20 | 25 | 27 | 31 | 34 | 36 | 50 | 52 | 54 | 64 | 67 | 68 | 73 | 77 | 78 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 09 | 11 | 16 | 24 | 31 | 33 | 36 | 42 | 45 | 52 | 55 | 56 | 63 | 65 | 72 | 73 | 76 | 79 | 80 |
| **TimesFM3_mv_ft** | 08 | 11 | 13 | 21 | 24 | 31 | 33 | 39 | 42 | 45 | 47 | 52 | 54 | 56 | 62 | 63 | 71 | 72 | 73 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 8.50e-06 | non-degenerate |
| `TimesFM3_ft` | 6.99e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 3.82e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 3.74e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (2 numbers) 52, 73
- **≥3/4 models**: (6 numbers) 09, 31, 52, 54, 73, 80
- **≥2/4 models**: (23 numbers) 03, 09, 11, 19, 20, 24, 31, 33, 36, 42, 45, 52, 54, 56, 63, 67, 71, 72, 73, 76, 77, 79, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
