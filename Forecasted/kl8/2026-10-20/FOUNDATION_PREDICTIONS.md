# KL8 TimesFM 3.0 Predictions — 2026-10-20

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2099 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 12 | 17 | 19 | 20 | 21 | 32 | 33 | 38 | 39 | 43 | 46 | 48 | 50 | 54 | 56 | 61 | 63 | 65 | 72 | 80 |
| **TimesFM3_ft** | 01 | 03 | 08 | 11 | 12 | 17 | 19 | 20 | 21 | 27 | 32 | 33 | 37 | 39 | 47 | 48 | 62 | 70 | 72 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 08 | 09 | 10 | 13 | 18 | 20 | 21 | 24 | 39 | 41 | 48 | 49 | 53 | 54 | 57 | 59 | 61 | 62 | 71 |
| **TimesFM3_mv_ft** | 01 | 03 | 08 | 09 | 18 | 19 | 20 | 33 | 39 | 40 | 41 | 46 | 48 | 50 | 54 | 57 | 59 | 61 | 62 | 75 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.30e-05 | non-degenerate |
| `TimesFM3_ft` | 8.80e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.66e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.97e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 20, 39, 48
- **≥3/4 models**: (11 numbers) 01, 08, 19, 20, 21, 33, 39, 48, 54, 61, 62
- **≥2/4 models**: (24 numbers) 01, 03, 08, 09, 12, 17, 18, 19, 20, 21, 32, 33, 39, 41, 46, 48, 50, 54, 57, 59, 61, 62, 72, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
