# KL8 TimesFM 3.0 Predictions — 2026-09-26

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2079 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 14 | 18 | 20 | 21 | 24 | 26 | 29 | 32 | 37 | 43 | 46 | 50 | 53 | 59 | 61 | 66 | 69 | 72 | 77 | 80 |
| **TimesFM3_ft** | 03 | 08 | 10 | 14 | 20 | 21 | 24 | 26 | 27 | 37 | 39 | 43 | 44 | 46 | 50 | 51 | 53 | 72 | 76 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 04 | 10 | 11 | 18 | 20 | 24 | 26 | 37 | 39 | 41 | 44 | 47 | 58 | 60 | 61 | 62 | 69 | 71 | 79 |
| **TimesFM3_mv_ft** | 04 | 09 | 11 | 17 | 18 | 20 | 24 | 26 | 41 | 44 | 46 | 47 | 51 | 58 | 60 | 61 | 62 | 69 | 71 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.21e-05 | non-degenerate |
| `TimesFM3_ft` | 9.73e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 1.32e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 1.01e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 20, 24, 26
- **≥3/4 models**: (9 numbers) 18, 20, 24, 26, 37, 44, 46, 61, 69
- **≥2/4 models**: (28 numbers) 04, 10, 11, 14, 18, 20, 21, 24, 26, 37, 39, 41, 43, 44, 46, 47, 50, 51, 53, 58, 60, 61, 62, 69, 71, 72, 79, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
