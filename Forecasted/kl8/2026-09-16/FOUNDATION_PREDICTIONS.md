# KL8 TimesFM 3.0 Predictions — 2026-09-16

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2069 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 05 | 06 | 13 | 14 | 25 | 28 | 32 | 34 | 38 | 39 | 42 | 53 | 54 | 58 | 63 | 66 | 68 | 69 | 72 |
| **TimesFM3_ft** | 03 | 05 | 07 | 13 | 14 | 21 | 28 | 32 | 34 | 39 | 42 | 46 | 50 | 53 | 62 | 63 | 66 | 71 | 73 | 76 |
| **TimesFM3_mv_zeroshot** | 04 | 05 | 13 | 14 | 23 | 27 | 30 | 34 | 38 | 39 | 46 | 48 | 55 | 56 | 57 | 58 | 64 | 75 | 78 | 79 |
| **TimesFM3_mv_ft** | 02 | 04 | 05 | 11 | 13 | 27 | 29 | 31 | 34 | 39 | 47 | 48 | 53 | 55 | 57 | 58 | 64 | 75 | 78 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 7.89e-06 | non-degenerate |
| `TimesFM3_ft` | 6.46e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.34e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.28e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 05, 13, 34, 39
- **≥3/4 models**: (7 numbers) 05, 13, 14, 34, 39, 53, 58
- **≥2/4 models**: (24 numbers) 03, 04, 05, 13, 14, 27, 28, 32, 34, 38, 39, 42, 46, 48, 53, 55, 57, 58, 63, 64, 66, 75, 78, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
