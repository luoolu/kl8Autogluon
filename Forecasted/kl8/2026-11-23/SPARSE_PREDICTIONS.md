# KL8 Sparse Statistical Predictions — 2026-11-23

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2133 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 09 | 16 | 17 | 18 | 19 | 25 | 28 | 31 | 33 | 35 | 44 | 54 | 57 | 58 | 59 | 62 | 63 | 64 | 77 |
| **Theta_s20** | 05 | 09 | 16 | 17 | 18 | 25 | 28 | 31 | 35 | 44 | 48 | 49 | 57 | 58 | 59 | 62 | 63 | 64 | 75 | 77 |
| **Theta_s40** | 05 | 09 | 16 | 17 | 18 | 25 | 28 | 31 | 35 | 43 | 44 | 48 | 52 | 57 | 58 | 59 | 62 | 63 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 14 | 15 | 16 | 21 | 27 | 35 | 39 | 50 | 51 | 53 | 54 | 63 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 39 | 44 | 51 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (3 numbers) 09, 35, 63
- **≥4/5 models**: (5 numbers) 09, 16, 35, 44, 63
- **≥3/5 models**: (17 numbers) 05, 09, 16, 17, 18, 25, 28, 31, 35, 44, 54, 57, 58, 59, 62, 63, 77
- **≥2/5 models**: (33 numbers) 02, 05, 07, 08, 09, 11, 12, 15, 16, 17, 18, 21, 25, 27, 28, 31, 35, 39, 44, 48, 51, 53, 54, 57, 58, 59, 62, 63, 64, 71, 73, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 5/5 █████ |
| 35 | 5/5 █████ |
| 63 | 5/5 █████ |
| 44 | 4/5 ████ |
| 16 | 4/5 ████ |
| 17 | 3/5 ███ |
| 62 | 3/5 ███ |
| 25 | 3/5 ███ |
| 28 | 3/5 ███ |
| 57 | 3/5 ███ |
| 59 | 3/5 ███ |
| 31 | 3/5 ███ |
| 58 | 3/5 ███ |
| 18 | 3/5 ███ |
| 05 | 3/5 ███ |
| 54 | 3/5 ███ |
| 77 | 3/5 ███ |
| 64 | 2/5 ██ |
| 48 | 2/5 ██ |
| 75 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 53 | 2/5 ██ |
| 73 | 2/5 ██ |
| 71 | 2/5 ██ |
| 07 | 2/5 ██ |
| 21 | 2/5 ██ |
| 15 | 2/5 ██ |
| 11 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
