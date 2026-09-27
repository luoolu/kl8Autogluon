# KL8 TimesFM 3.0 Predictions — 2026-09-28

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2081 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 06 | 07 | 11 | 20 | 25 | 28 | 30 | 32 | 35 | 37 | 48 | 50 | 53 | 57 | 68 | 71 | 76 | 77 | 80 |
| **TimesFM3_ft** | 07 | 10 | 11 | 12 | 25 | 28 | 30 | 33 | 35 | 43 | 46 | 50 | 53 | 56 | 57 | 68 | 71 | 74 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 04 | 09 | 10 | 11 | 13 | 28 | 30 | 33 | 37 | 38 | 39 | 46 | 47 | 50 | 56 | 57 | 61 | 66 | 76 | 77 |
| **TimesFM3_mv_ft** | 09 | 10 | 11 | 28 | 30 | 31 | 33 | 37 | 38 | 41 | 46 | 47 | 50 | 51 | 56 | 57 | 61 | 66 | 68 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.56e-05 | non-degenerate |
| `TimesFM3_ft` | 1.33e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.30e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.45e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 11, 28, 30, 50, 57, 77
- **≥3/4 models**: (13 numbers) 10, 11, 28, 30, 33, 37, 46, 50, 56, 57, 68, 76, 77
- **≥2/4 models**: (23 numbers) 07, 09, 10, 11, 25, 28, 30, 33, 35, 37, 38, 46, 47, 50, 53, 56, 57, 61, 66, 68, 71, 76, 77


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
