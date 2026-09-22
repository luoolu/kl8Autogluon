# KL8 TimesFM 3.0 Predictions — 2026-09-23

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2076 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: FAILED (Could not import module 'BloomPreTrainedModel'. Are this object's requirements defined correctly?)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 03 | 12 | 14 | 15 | 18 | 28 | 33 | 35 | 37 | 38 | 47 | 49 | 57 | 65 | 66 | 69 | 71 | 74 | 76 |
| **TimesFM3_mv_zeroshot** | 02 | 05 | 07 | 18 | 28 | 33 | 34 | 35 | 41 | 44 | 48 | 49 | 50 | 57 | 62 | 71 | 72 | 74 | 78 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.46e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.29e-05 | non-degenerate |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 02, 18, 28, 33, 35, 49, 57, 71, 74
- **≥1/2 models**: (31 numbers) 02, 03, 05, 07, 12, 14, 15, 18, 28, 33, 34, 35, 37, 38, 41, 44, 47, 48, 49, 50, 57, 62, 65, 66, 69, 71, 72, 74, 76, 78, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
