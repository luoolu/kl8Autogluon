# KL8 TimesFM 3.0 Predictions — 2026-09-06

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2059 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 08 | 10 | 17 | 19 | 20 | 25 | 43 | 50 | 51 | 55 | 57 | 66 | 68 | 69 | 71 | 73 | 75 | 77 | 80 |
| **TimesFM3_ft** | 06 | 08 | 10 | 17 | 19 | 20 | 27 | 34 | 41 | 46 | 51 | 57 | 66 | 68 | 69 | 71 | 73 | 74 | 75 | 80 |
| **TimesFM3_mv_zeroshot** | 06 | 15 | 17 | 19 | 20 | 21 | 28 | 31 | 33 | 41 | 46 | 48 | 50 | 51 | 56 | 62 | 64 | 65 | 74 | 77 |
| **TimesFM3_mv_ft** | 05 | 06 | 08 | 14 | 15 | 17 | 19 | 21 | 28 | 33 | 41 | 46 | 48 | 51 | 56 | 62 | 64 | 65 | 74 | 77 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.82e-05 | non-degenerate |
| `TimesFM3_ft` | 1.68e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 6.32e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 6.95e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 06, 17, 19, 51
- **≥3/4 models**: (10 numbers) 06, 08, 17, 19, 20, 41, 46, 51, 74, 77
- **≥2/4 models**: (29 numbers) 06, 08, 10, 15, 17, 19, 20, 21, 28, 33, 41, 46, 48, 50, 51, 56, 57, 62, 64, 65, 66, 68, 69, 71, 73, 74, 75, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
