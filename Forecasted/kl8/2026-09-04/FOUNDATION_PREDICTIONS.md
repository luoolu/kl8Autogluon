# KL8 TimesFM 3.0 Predictions — 2026-09-04

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2057 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 18 | 19 | 26 | 27 | 39 | 50 | 53 | 54 | 57 | 61 | 62 | 66 | 69 | 71 | 73 | 74 | 75 | 77 | 80 |
| **TimesFM3_ft** | 19 | 25 | 27 | 29 | 50 | 51 | 53 | 54 | 55 | 57 | 61 | 62 | 66 | 69 | 71 | 73 | 74 | 75 | 76 | 80 |
| **TimesFM3_mv_zeroshot** | 08 | 09 | 13 | 14 | 21 | 24 | 26 | 27 | 33 | 38 | 48 | 49 | 53 | 62 | 63 | 67 | 73 | 74 | 76 | 79 |
| **TimesFM3_mv_ft** | 09 | 13 | 14 | 21 | 24 | 26 | 27 | 33 | 37 | 38 | 48 | 50 | 53 | 55 | 62 | 63 | 71 | 73 | 74 | 76 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.39e-05 | non-degenerate |
| `TimesFM3_ft` | 1.41e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.14e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 3.98e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 27, 53, 62, 73, 74
- **≥3/4 models**: (9 numbers) 26, 27, 50, 53, 62, 71, 73, 74, 76
- **≥2/4 models**: (27 numbers) 09, 13, 14, 19, 21, 24, 26, 27, 33, 38, 48, 50, 53, 54, 55, 57, 61, 62, 63, 66, 69, 71, 73, 74, 75, 76, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
