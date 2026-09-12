# KL8 TimesFM 3.0 Predictions — 2026-09-13

Model: `google/timesfm-3.0-pytorch` (330.7M params) — zero-shot + LoRA fine-tuned, univariate + native multivariate

Training rows used: 2066 draws

Framing: 80 per-number 0/1 occupancy series (E103), issue axis (E95)

LoRA adapter: reused `lora_2026234` (trained ≤ current cutoff)



## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **TimesFM3_zeroshot** | 03 | 10 | 17 | 19 | 27 | 33 | 34 | 38 | 45 | 50 | 51 | 55 | 57 | 59 | 62 | 63 | 66 | 69 | 72 | 73 |
| **TimesFM3_ft** | 10 | 11 | 14 | 19 | 20 | 27 | 28 | 33 | 34 | 35 | 38 | 41 | 43 | 46 | 50 | 62 | 63 | 66 | 69 | 71 |
| **TimesFM3_mv_zeroshot** | 10 | 19 | 21 | 27 | 28 | 33 | 35 | 38 | 43 | 48 | 53 | 55 | 57 | 63 | 64 | 66 | 67 | 71 | 75 | 79 |
| **TimesFM3_mv_ft** | 10 | 19 | 20 | 21 | 23 | 27 | 28 | 33 | 35 | 37 | 38 | 43 | 48 | 53 | 55 | 57 | 63 | 67 | 75 | 79 |


## Score dispersion (degeneracy check)

Near-zero **score-variance** means the model assigns essentially the same probability to all 80 numbers, so its top-20 is decided by tie-break order rather than signal (E112). Read every row below before trusting a pool.

| Model | score-variance | verdict |
|-------|----------------|---------|
| `TimesFM3_zeroshot` | 1.36e-05 | non-degenerate |
| `TimesFM3_ft` | 1.10e-05 | non-degenerate |
| `TimesFM3_mv_zeroshot` | 1.48e-04 | non-degenerate |
| `TimesFM3_mv_ft` | 9.36e-05 | non-degenerate |


## Cross-model consensus

- **≥4/4 models**: (6 numbers) 10, 19, 27, 33, 38, 63
- **≥3/4 models**: (12 numbers) 10, 19, 27, 28, 33, 35, 38, 43, 55, 57, 63, 66
- **≥2/4 models**: (24 numbers) 10, 19, 20, 21, 27, 28, 33, 34, 35, 38, 43, 48, 50, 53, 55, 57, 62, 63, 66, 67, 69, 71, 75, 79


> **Tracked signal stream — not wired into SOTA pool selection.** E112/E115/E135-E136/E141 have confirmed 29 times that KL8 per-number draws are indistinguishable from i.i.d. Bernoulli(0.25); a bigger or newer foundation model cannot extract signal that is not in a fair draw. Promotion requires the pre-registered E142 verdict (`experiments/e142_timesfm3/`) to clear a bootstrap 95% CI lower bound above 0.25 — nothing less.
