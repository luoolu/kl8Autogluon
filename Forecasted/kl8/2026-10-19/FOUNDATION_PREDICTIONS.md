# KL8 TimesFM 3.0 Predictions — 2026-10-19

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2098 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026265` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 11 | 12 | 13 | 14 | 17 | 19 | 20 | 32 | 37 | 41 | 48 | 50 | 52 | 56 | 57 | 65 | 66 | 67 | 76 | 77 |
| **TimesFM3_ft** | 03 | 11 | 12 | 17 | 20 | 24 | 27 | 28 | 32 | 33 | 37 | 39 | 48 | 57 | 62 | 65 | 66 | 67 | 69 | 70 |
| **TimesFM3_mv_zeroshot** | 01 | 02 | 06 | 07 | 14 | 17 | 18 | 19 | 27 | 37 | 41 | 45 | 46 | 47 | 51 | 56 | 63 | 65 | 67 | 77 |
| **TimesFM3_mv_ft** | 01 | 06 | 07 | 09 | 17 | 18 | 20 | 27 | 31 | 37 | 39 | 41 | 45 | 46 | 51 | 56 | 63 | 65 | 67 | 71 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.67e-05 | non-degenerate |
| `TimesFM3_ft` | 9.49e-06 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 5.80e-05 | non-degenerate |
| `TimesFM3_mv_ft` | 4.83e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (4 numbers) 17, 37, 65, 67
- **≥3/4 models**: (8 numbers) 17, 20, 27, 37, 41, 56, 65, 67
- **≥2/4 models**: (26 numbers) 01, 06, 07, 11, 12, 14, 17, 18, 19, 20, 27, 32, 37, 39, 41, 45, 46, 48, 51, 56, 57, 63, 65, 66, 67, 77


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
