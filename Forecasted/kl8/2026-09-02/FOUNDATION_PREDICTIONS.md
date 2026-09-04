# KL8 TimesFM 3.0 Predictions — 2026-09-02

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2055 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 18 | 32 | 34 | 36 | 39 | 41 | 42 | 44 | 48 | 50 | 51 | 54 | 55 | 59 | 62 | 69 | 73 | 76 | 80 |
| **TimesFM3_ft** | 02 | 03 | 10 | 18 | 21 | 28 | 36 | 39 | 41 | 42 | 44 | 48 | 50 | 51 | 52 | 53 | 55 | 61 | 62 | 80 |
| **TimesFM3_mv_zeroshot** | 05 | 20 | 23 | 26 | 27 | 32 | 33 | 41 | 42 | 44 | 45 | 55 | 56 | 57 | 61 | 62 | 63 | 71 | 73 | 77 |
| **TimesFM3_mv_ft** | 10 | 20 | 23 | 27 | 31 | 32 | 33 | 41 | 42 | 44 | 45 | 51 | 55 | 56 | 57 | 62 | 71 | 73 | 77 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.52e-05 | non-degenerate |
| `TimesFM3_ft` | 1.22e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 7.30e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.81e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (5 numbers) 41, 42, 44, 55, 62
- **≥3/4 models**: (8 numbers) 32, 41, 42, 44, 51, 55, 62, 73
- **≥2/4 models**: (26 numbers) 02, 10, 18, 20, 23, 27, 32, 33, 36, 39, 41, 42, 44, 45, 48, 50, 51, 55, 56, 57, 61, 62, 71, 73, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
