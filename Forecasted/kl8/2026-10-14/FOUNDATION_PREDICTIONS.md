# KL8 TimesFM 3.0 Predictions — 2026-10-14

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2093 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 08 | 10 | 13 | 16 | 21 | 26 | 34 | 41 | 45 | 46 | 49 | 53 | 54 | 55 | 63 | 65 | 71 | 74 | 76 |
| **TimesFM3_ft** | 03 | 07 | 11 | 12 | 14 | 19 | 22 | 26 | 27 | 32 | 40 | 41 | 43 | 63 | 64 | 67 | 71 | 74 | 76 | 77 |
| **TimesFM3_mv_zeroshot** | 01 | 03 | 05 | 09 | 15 | 21 | 26 | 31 | 37 | 39 | 41 | 44 | 47 | 53 | 54 | 60 | 63 | 66 | 74 | 76 |
| **TimesFM3_mv_ft** | 01 | 05 | 08 | 09 | 15 | 21 | 37 | 39 | 40 | 41 | 44 | 47 | 51 | 53 | 54 | 62 | 63 | 65 | 66 | 76 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.19e-05 | non-degenerate |
| `TimesFM3_ft` | 9.03e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.42e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 5.08e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (3 numbers) 41, 63, 76
- **≥3/4 models**: (9 numbers) 03, 21, 26, 41, 53, 54, 63, 74, 76
- **≥2/4 models**: (22 numbers) 01, 03, 05, 08, 09, 15, 21, 26, 37, 39, 40, 41, 44, 47, 53, 54, 63, 65, 66, 71, 74, 76


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
