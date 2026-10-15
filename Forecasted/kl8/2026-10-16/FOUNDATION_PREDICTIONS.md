# KL8 TimesFM 3.0 Predictions — 2026-10-16

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2095 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 06 | 09 | 11 | 13 | 19 | 20 | 26 | 27 | 33 | 39 | 43 | 44 | 60 | 63 | 65 | 66 | 68 | 74 | 77 | 80 |
| **TimesFM3_ft** | 01 | 04 | 09 | 11 | 19 | 21 | 27 | 33 | 38 | 40 | 41 | 43 | 44 | 47 | 52 | 54 | 63 | 65 | 70 | 78 |
| **TimesFM3_mv_zeroshot** | 09 | 11 | 12 | 13 | 20 | 21 | 29 | 31 | 34 | 37 | 39 | 41 | 44 | 50 | 51 | 62 | 63 | 74 | 77 | 80 |
| **TimesFM3_mv_ft** | 09 | 11 | 12 | 20 | 21 | 26 | 29 | 31 | 33 | 34 | 37 | 41 | 47 | 48 | 51 | 62 | 63 | 73 | 77 | 80 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.28e-05 | non-degenerate |
| `TimesFM3_ft` | 8.58e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 4.55e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.59e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 09, 11, 63
- **≥3/4 models**: (10 numbers) 09, 11, 20, 21, 33, 41, 44, 63, 77, 80
- **≥2/4 models**: (26 numbers) 09, 11, 12, 13, 19, 20, 21, 26, 27, 29, 31, 33, 34, 37, 39, 41, 43, 44, 47, 51, 62, 63, 65, 74, 77, 80


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
