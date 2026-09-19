# KL8 TimesFM 3.0 Predictions — 2026-09-20

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2073 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: FAILED (Could not import module 'BloomPreTrainedModel'. Are this object's requirements defined correctly?)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 04 | 08 | 14 | 15 | 17 | 19 | 21 | 33 | 48 | 49 | 52 | 53 | 62 | 63 | 65 | 71 | 73 | 74 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 04 | 08 | 10 | 18 | 27 | 28 | 48 | 49 | 51 | 53 | 59 | 62 | 63 | 66 | 70 | 71 | 73 | 74 | 76 | 78 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.89e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.52e-05 | non-degenerate |


## Cross-model consensus

- **≥2/2 models**: (11 numbers) 04, 08, 48, 49, 53, 62, 63, 71, 73, 74, 76
- **≥1/2 models**: (29 numbers) 04, 08, 10, 14, 15, 17, 18, 19, 21, 27, 28, 33, 48, 49, 51, 52, 53, 59, 62, 63, 65, 66, 70, 71, 73, 74, 76, 77, 78


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
