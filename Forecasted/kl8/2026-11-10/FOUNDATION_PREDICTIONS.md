# KL8 TimesFM 3.0 Predictions — 2026-11-10

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2120 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026296` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 02 | 07 | 09 | 11 | 12 | 16 | 19 | 25 | 27 | 33 | 35 | 41 | 43 | 44 | 49 | 50 | 62 | 66 | 72 | 73 |
| **TimesFM3_ft** | 02 | 09 | 11 | 19 | 21 | 25 | 27 | 37 | 39 | 44 | 45 | 47 | 49 | 50 | 51 | 54 | 62 | 66 | 72 | 73 |
| **TimesFM3_mv_zeroshot** | 02 | 03 | 07 | 11 | 12 | 16 | 18 | 19 | 21 | 25 | 27 | 33 | 35 | 37 | 41 | 44 | 51 | 56 | 60 | 76 |
| **TimesFM3_mv_ft** | 02 | 03 | 05 | 11 | 16 | 18 | 19 | 21 | 25 | 27 | 33 | 35 | 37 | 44 | 48 | 56 | 59 | 60 | 75 | 76 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 2.01e-04 | non-degenerate |
| `TimesFM3_ft` | 7.56e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.91e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 3.55e-04 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 02, 11, 19, 25, 27, 44
- **≥3/4 models**: (11 numbers) 02, 11, 16, 19, 21, 25, 27, 33, 35, 37, 44
- **≥2/4 models**: (27 numbers) 02, 03, 07, 09, 11, 12, 16, 18, 19, 21, 25, 27, 33, 35, 37, 41, 44, 49, 50, 51, 56, 60, 62, 66, 72, 73, 76


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
