# KL8 TimesFM 3.0 Predictions — 2026-10-21

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2100 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 01 | 10 | 11 | 13 | 14 | 16 | 20 | 21 | 27 | 41 | 46 | 50 | 53 | 54 | 55 | 64 | 66 | 71 | 74 | 77 |
| **TimesFM3_ft** | 01 | 08 | 10 | 11 | 16 | 18 | 27 | 30 | 37 | 41 | 44 | 46 | 49 | 54 | 59 | 62 | 66 | 67 | 70 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 13 | 15 | 16 | 19 | 20 | 22 | 29 | 31 | 38 | 41 | 46 | 48 | 50 | 57 | 59 | 65 | 71 | 72 | 73 |
| **TimesFM3_mv_ft** | 01 | 03 | 13 | 15 | 16 | 19 | 20 | 29 | 30 | 31 | 35 | 38 | 41 | 44 | 46 | 47 | 55 | 59 | 65 | 73 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.19e-05 | non-degenerate |
| `TimesFM3_ft` | 5.36e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.26e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 6.23e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 01, 16, 41, 46
- **≥3/4 models**: (7 numbers) 01, 13, 16, 20, 41, 46, 59
- **≥2/4 models**: (25 numbers) 01, 10, 11, 13, 15, 16, 19, 20, 27, 29, 30, 31, 38, 41, 44, 46, 50, 54, 55, 59, 65, 66, 71, 73, 77


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
