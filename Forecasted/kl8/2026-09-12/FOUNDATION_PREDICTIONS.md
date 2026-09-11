# KL8 TimesFM 3.0 Predictions — 2026-09-12

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2065 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 10 | 18 | 38 | 39 | 45 | 46 | 50 | 51 | 53 | 55 | 57 | 63 | 66 | 70 | 72 | 73 | 74 | 76 | 80 |
| **TimesFM3_ft** | 02 | 10 | 11 | 18 | 27 | 28 | 38 | 41 | 45 | 46 | 49 | 50 | 53 | 55 | 63 | 66 | 67 | 69 | 73 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 11 | 15 | 19 | 21 | 27 | 29 | 50 | 54 | 57 | 58 | 60 | 63 | 64 | 65 | 67 | 72 | 73 | 74 | 78 |
| **TimesFM3_mv_ft** | 11 | 15 | 18 | 19 | 21 | 27 | 29 | 37 | 43 | 50 | 51 | 57 | 58 | 63 | 64 | 67 | 72 | 73 | 77 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.52e-04 | non-degenerate |
| `TimesFM3_ft` | 2.00e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 7.72e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 6.43e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 50, 63, 73
- **≥3/4 models**: (9 numbers) 11, 18, 27, 50, 57, 63, 67, 72, 73
- **≥2/4 models**: (26 numbers) 10, 11, 15, 18, 19, 21, 27, 29, 38, 45, 46, 50, 51, 53, 55, 57, 58, 63, 64, 66, 67, 72, 73, 74, 78, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
