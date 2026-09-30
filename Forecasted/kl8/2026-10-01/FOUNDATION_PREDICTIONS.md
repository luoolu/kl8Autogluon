# KL8 TimesFM 3.0 Predictions — 2026-10-01

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2084 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 14 | 18 | 19 | 20 | 21 | 28 | 30 | 33 | 34 | 44 | 48 | 50 | 52 | 66 | 68 | 71 | 74 | 75 | 76 | 80 |
| **TimesFM3_ft** | 07 | 09 | 12 | 14 | 20 | 25 | 26 | 28 | 33 | 34 | 37 | 39 | 44 | 50 | 51 | 64 | 71 | 72 | 74 | 80 |
| **TimesFM3_mv_zeroshot** | 07 | 09 | 15 | 17 | 20 | 21 | 23 | 30 | 38 | 44 | 48 | 54 | 63 | 68 | 69 | 71 | 73 | 74 | 75 | 80 |
| **TimesFM3_mv_ft** | 07 | 09 | 15 | 17 | 20 | 21 | 23 | 30 | 33 | 38 | 44 | 48 | 52 | 68 | 69 | 70 | 71 | 74 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.22e-05 | non-degenerate |
| `TimesFM3_ft` | 1.23e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.37e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.08e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 20, 44, 71, 74, 80
- **≥3/4 models**: (12 numbers) 07, 09, 20, 21, 30, 33, 44, 48, 68, 71, 74, 80
- **≥2/4 models**: (23 numbers) 07, 09, 14, 15, 17, 20, 21, 23, 28, 30, 33, 34, 38, 44, 48, 50, 52, 68, 69, 71, 74, 75, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
