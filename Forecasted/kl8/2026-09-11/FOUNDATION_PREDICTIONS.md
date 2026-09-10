# KL8 TimesFM 3.0 Predictions — 2026-09-11

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2064 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 07 | 10 | 13 | 15 | 21 | 26 | 34 | 37 | 38 | 39 | 50 | 51 | 54 | 55 | 57 | 65 | 68 | 73 | 76 |
| **TimesFM3_ft** | 10 | 11 | 20 | 21 | 27 | 34 | 37 | 38 | 39 | 49 | 50 | 52 | 54 | 55 | 62 | 65 | 68 | 73 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 07 | 10 | 11 | 14 | 15 | 22 | 27 | 28 | 32 | 34 | 37 | 43 | 52 | 54 | 62 | 63 | 72 | 77 | 80 |
| **TimesFM3_mv_ft** | 02 | 07 | 08 | 09 | 10 | 11 | 14 | 17 | 19 | 22 | 28 | 32 | 34 | 37 | 43 | 46 | 52 | 62 | 63 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.84e-05 | non-degenerate |
| `TimesFM3_ft` | 1.29e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.56e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 7.76e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 10, 34, 37
- **≥3/4 models**: (8 numbers) 07, 10, 11, 34, 37, 52, 54, 62
- **≥2/4 models**: (28 numbers) 02, 07, 10, 11, 14, 15, 21, 22, 27, 28, 32, 34, 37, 38, 39, 43, 50, 52, 54, 55, 62, 63, 65, 68, 73, 76, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
