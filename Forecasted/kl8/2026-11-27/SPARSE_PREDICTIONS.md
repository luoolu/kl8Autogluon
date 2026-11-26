# KL8 Sparse Statistical Predictions — 2026-11-27

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2137 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 09 | 14 | 15 | 16 | 17 | 25 | 35 | 36 | 44 | 46 | 49 | 53 | 56 | 58 | 61 | 63 | 66 | 71 | 77 |
| **Theta_s20** | 08 | 09 | 14 | 15 | 16 | 17 | 25 | 28 | 35 | 36 | 44 | 49 | 53 | 56 | 57 | 58 | 63 | 66 | 71 | 77 |
| **Theta_s40** | 09 | 16 | 17 | 25 | 28 | 35 | 36 | 44 | 49 | 52 | 53 | 56 | 57 | 58 | 61 | 63 | 66 | 71 | 75 | 77 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 50 | 51 | 52 | 53 | 54 | 62 | 63 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 39 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 80 |


## Cross-model consensus

- **≥5/5 models**: (5 numbers) 09, 35, 53, 63, 71
- **≥4/5 models**: (9 numbers) 08, 09, 15, 16, 35, 44, 53, 63, 71
- **≥3/5 models**: (18 numbers) 08, 09, 15, 16, 17, 25, 35, 36, 44, 49, 52, 53, 56, 58, 63, 66, 71, 77
- **≥2/5 models**: (31 numbers) 02, 07, 08, 09, 11, 12, 14, 15, 16, 17, 21, 25, 27, 28, 35, 36, 44, 49, 51, 52, 53, 54, 56, 57, 58, 61, 63, 66, 71, 73, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 35 | 5/5 █████ |
| 71 | 5/5 █████ |
| 63 | 5/5 █████ |
| 09 | 5/5 █████ |
| 53 | 5/5 █████ |
| 16 | 4/5 ████ |
| 15 | 4/5 ████ |
| 08 | 4/5 ████ |
| 44 | 4/5 ████ |
| 25 | 3/5 ███ |
| 17 | 3/5 ███ |
| 49 | 3/5 ███ |
| 56 | 3/5 ███ |
| 66 | 3/5 ███ |
| 36 | 3/5 ███ |
| 77 | 3/5 ███ |
| 58 | 3/5 ███ |
| 52 | 3/5 ███ |
| 14 | 2/5 ██ |
| 61 | 2/5 ██ |
| 28 | 2/5 ██ |
| 57 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 73 | 2/5 ██ |
| 07 | 2/5 ██ |
| 54 | 2/5 ██ |
| 21 | 2/5 ██ |
| 11 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
