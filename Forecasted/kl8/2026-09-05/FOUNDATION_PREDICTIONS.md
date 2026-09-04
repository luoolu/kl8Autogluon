# KL8 TimesFM 3.0 Predictions — 2026-09-05

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2058 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 07 | 15 | 21 | 28 | 32 | 36 | 37 | 38 | 42 | 51 | 53 | 55 | 57 | 65 | 66 | 71 | 72 | 73 | 74 |
| **TimesFM3_ft** | 05 | 06 | 07 | 10 | 12 | 15 | 21 | 28 | 32 | 35 | 37 | 50 | 51 | 53 | 55 | 57 | 66 | 71 | 74 | 75 |
| **TimesFM3_mv_zeroshot** | 01 | 07 | 09 | 14 | 26 | 28 | 29 | 37 | 41 | 48 | 50 | 53 | 55 | 56 | 63 | 64 | 65 | 71 | 76 | 77 |
| **TimesFM3_mv_ft** | 01 | 05 | 07 | 09 | 14 | 21 | 28 | 29 | 37 | 38 | 41 | 48 | 53 | 55 | 56 | 63 | 64 | 65 | 76 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.31e-05 | non-degenerate |
| `TimesFM3_ft` | 1.18e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.43e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.88e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 07, 28, 37, 53, 55
- **≥3/4 models**: (8 numbers) 07, 21, 28, 37, 53, 55, 65, 71
- **≥2/4 models**: (29 numbers) 01, 05, 06, 07, 09, 14, 15, 21, 28, 29, 32, 37, 38, 41, 48, 50, 51, 53, 55, 56, 57, 63, 64, 65, 66, 71, 74, 76, 77


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
