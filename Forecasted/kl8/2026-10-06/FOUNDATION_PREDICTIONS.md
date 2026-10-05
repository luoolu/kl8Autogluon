# KL8 TimesFM 3.0 Predictions — 2026-10-06

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2085 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 14 | 19 | 20 | 23 | 24 | 28 | 32 | 35 | 39 | 41 | 42 | 48 | 62 | 70 | 71 | 72 | 74 | 76 | 80 |
| **TimesFM3_ft** | 06 | 07 | 14 | 19 | 20 | 24 | 32 | 34 | 37 | 39 | 41 | 42 | 43 | 45 | 46 | 62 | 71 | 72 | 76 | 80 |
| **TimesFM3_mv_zeroshot** | 10 | 20 | 21 | 26 | 31 | 32 | 33 | 35 | 37 | 44 | 46 | 55 | 56 | 63 | 71 | 72 | 73 | 75 | 77 | 80 |
| **TimesFM3_mv_ft** | 08 | 10 | 19 | 20 | 21 | 24 | 26 | 31 | 32 | 33 | 37 | 44 | 55 | 56 | 63 | 71 | 73 | 75 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.60e-05 | non-degenerate |
| `TimesFM3_ft` | 1.15e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.99e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.60e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 20, 32, 71, 80
- **≥3/4 models**: (8 numbers) 19, 20, 24, 32, 37, 71, 72, 80
- **≥2/4 models**: (29 numbers) 06, 10, 14, 19, 20, 21, 24, 26, 31, 32, 33, 35, 37, 39, 41, 42, 44, 46, 55, 56, 62, 63, 71, 72, 73, 75, 76, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
