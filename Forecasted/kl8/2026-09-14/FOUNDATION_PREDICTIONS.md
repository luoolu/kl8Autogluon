# KL8 TimesFM 3.0 Predictions — 2026-09-14

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2067 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 01 | 02 | 07 | 08 | 10 | 17 | 18 | 19 | 28 | 32 | 33 | 38 | 39 | 46 | 50 | 51 | 53 | 65 | 66 | 72 |
| **TimesFM3_ft** | 02 | 07 | 08 | 10 | 11 | 18 | 20 | 28 | 32 | 33 | 35 | 37 | 46 | 50 | 51 | 53 | 62 | 69 | 72 | 80 |
| **TimesFM3_mv_zeroshot** | 09 | 10 | 15 | 18 | 19 | 26 | 36 | 37 | 38 | 39 | 40 | 45 | 48 | 51 | 57 | 62 | 63 | 72 | 74 | 79 |
| **TimesFM3_mv_ft** | 09 | 10 | 11 | 18 | 19 | 36 | 37 | 38 | 40 | 41 | 43 | 45 | 48 | 51 | 55 | 63 | 72 | 74 | 78 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 8.39e-06 | non-degenerate |
| `TimesFM3_ft` | 8.77e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.27e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.62e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 10, 18, 51, 72
- **≥3/4 models**: (7 numbers) 10, 18, 19, 37, 38, 51, 72
- **≥2/4 models**: (27 numbers) 02, 07, 08, 09, 10, 11, 18, 19, 28, 32, 33, 36, 37, 38, 39, 40, 45, 46, 48, 50, 51, 53, 62, 63, 72, 74, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
