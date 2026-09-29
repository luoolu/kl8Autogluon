# KL8 TimesFM 3.0 Predictions — 2026-09-30

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2083 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 07 | 12 | 14 | 16 | 17 | 19 | 20 | 21 | 28 | 34 | 39 | 42 | 44 | 46 | 66 | 72 | 74 | 76 | 80 |
| **TimesFM3_ft** | 03 | 07 | 08 | 12 | 14 | 17 | 19 | 20 | 21 | 28 | 35 | 39 | 41 | 42 | 44 | 66 | 72 | 76 | 78 | 80 |
| **TimesFM3_mv_zeroshot** | 06 | 09 | 10 | 11 | 14 | 15 | 17 | 18 | 21 | 33 | 44 | 48 | 50 | 57 | 62 | 63 | 74 | 76 | 77 | 78 |
| **TimesFM3_mv_ft** | 06 | 09 | 10 | 11 | 17 | 18 | 28 | 33 | 40 | 41 | 44 | 48 | 50 | 57 | 62 | 63 | 68 | 76 | 77 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.54e-05 | non-degenerate |
| `TimesFM3_ft` | 1.40e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 1.50e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 1.20e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 17, 44, 76
- **≥3/4 models**: (7 numbers) 14, 17, 21, 28, 44, 76, 78
- **≥2/4 models**: (31 numbers) 03, 06, 07, 09, 10, 11, 12, 14, 17, 18, 19, 20, 21, 28, 33, 39, 41, 42, 44, 48, 50, 57, 62, 63, 66, 72, 74, 76, 77, 78, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
