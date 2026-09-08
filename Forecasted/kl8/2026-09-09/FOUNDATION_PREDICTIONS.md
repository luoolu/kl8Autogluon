# KL8 TimesFM 3.0 Predictions — 2026-09-09

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2062 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 08 | 09 | 11 | 16 | 26 | 32 | 33 | 38 | 43 | 46 | 50 | 54 | 55 | 63 | 66 | 68 | 71 | 76 | 77 |
| **TimesFM3_ft** | 08 | 09 | 11 | 16 | 32 | 33 | 37 | 43 | 46 | 50 | 55 | 62 | 63 | 66 | 68 | 69 | 71 | 73 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 06 | 13 | 14 | 27 | 28 | 29 | 32 | 46 | 50 | 54 | 55 | 56 | 63 | 65 | 69 | 70 | 75 | 76 | 77 | 78 |
| **TimesFM3_mv_ft** | 09 | 22 | 27 | 28 | 29 | 32 | 44 | 46 | 54 | 55 | 56 | 59 | 60 | 63 | 65 | 69 | 75 | 76 | 77 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.10e-05 | non-degenerate |
| `TimesFM3_ft` | 9.34e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.83e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.27e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 32, 46, 55, 63, 76, 77
- **≥3/4 models**: (10 numbers) 09, 32, 46, 50, 54, 55, 63, 69, 76, 77
- **≥2/4 models**: (26 numbers) 06, 08, 09, 11, 16, 27, 28, 29, 32, 33, 43, 46, 50, 54, 55, 56, 63, 65, 66, 68, 69, 71, 75, 76, 77, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
