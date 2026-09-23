# KL8 TimesFM 3.0 Predictions — 2026-09-24

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2077 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: FAILED (Could not import module 'BloomPreTrainedModel'. Are this object's requirements defined correctly?)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 03 | 04 | 09 | 12 | 13 | 14 | 21 | 29 | 34 | 39 | 41 | 43 | 56 | 57 | 63 | 65 | 69 | 71 | 77 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 06 | 12 | 14 | 18 | 23 | 24 | 29 | 34 | 36 | 37 | 39 | 53 | 54 | 61 | 65 | 71 | 79 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.67e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 8.34e-05 | non-degenerate |


## Cross-model consensus

- **≥2/2 models**: (9 numbers) 02, 03, 12, 14, 29, 34, 39, 65, 71
- **≥1/2 models**: (31 numbers) 02, 03, 04, 06, 09, 12, 13, 14, 18, 21, 23, 24, 29, 34, 36, 37, 39, 41, 43, 53, 54, 56, 57, 61, 63, 65, 69, 71, 77, 79, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
