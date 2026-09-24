# KL8 TimesFM 3.0 Predictions — 2026-09-25

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2078 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: FAILED (Could not import module 'BloomPreTrainedModel'. Are this object's requirements defined correctly?)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 03 | 14 | 16 | 18 | 20 | 21 | 26 | 28 | 33 | 54 | 57 | 60 | 66 | 69 | 71 | 74 | 76 | 77 | 80 |
| **TimesFM3_mv_zeroshot** | 02 | 10 | 13 | 18 | 20 | 24 | 41 | 43 | 44 | 53 | 55 | 57 | 58 | 62 | 63 | 66 | 69 | 71 | 73 | 76 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.32e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.83e-05 | non-degenerate |


## Cross-model consensus

- **≥2/2 models**: (8 numbers) 02, 18, 20, 57, 66, 69, 71, 76
- **≥1/2 models**: (32 numbers) 02, 03, 10, 13, 14, 16, 18, 20, 21, 24, 26, 28, 33, 41, 43, 44, 53, 54, 55, 57, 58, 60, 62, 63, 66, 69, 71, 73, 74, 76, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
