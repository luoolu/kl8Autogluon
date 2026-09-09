# KL8 TimesFM 3.0 Predictions — 2026-09-10

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2063 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 10 | 19 | 20 | 26 | 28 | 30 | 32 | 34 | 37 | 38 | 41 | 47 | 52 | 53 | 54 | 55 | 63 | 74 | 80 |
| **TimesFM3_ft** | 10 | 19 | 20 | 28 | 29 | 32 | 33 | 37 | 38 | 41 | 46 | 49 | 50 | 52 | 53 | 55 | 63 | 69 | 74 | 80 |
| **TimesFM3_mv_zeroshot** | 01 | 10 | 14 | 18 | 21 | 26 | 33 | 34 | 35 | 37 | 41 | 45 | 53 | 57 | 62 | 63 | 68 | 69 | 73 | 74 |
| **TimesFM3_mv_ft** | 01 | 14 | 19 | 21 | 28 | 33 | 34 | 35 | 37 | 41 | 48 | 53 | 57 | 60 | 62 | 63 | 69 | 73 | 74 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.47e-05 | non-degenerate |
| `TimesFM3_ft` | 1.24e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.51e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.97e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 37, 41, 53, 63, 74
- **≥3/4 models**: (12 numbers) 10, 19, 28, 33, 34, 37, 41, 53, 63, 69, 74, 80
- **≥2/4 models**: (25 numbers) 01, 10, 14, 19, 20, 21, 26, 28, 32, 33, 34, 35, 37, 38, 41, 52, 53, 55, 57, 62, 63, 69, 73, 74, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
