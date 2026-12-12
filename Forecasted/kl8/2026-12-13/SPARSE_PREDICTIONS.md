# KL8 Sparse Statistical Predictions — 2026-12-13

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2153 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 05 | 06 | 09 | 10 | 13 | 19 | 21 | 22 | 23 | 27 | 35 | 42 | 48 | 49 | 55 | 57 | 59 | 77 |
| **Theta_s20** | 02 | 05 | 09 | 10 | 13 | 17 | 19 | 21 | 22 | 23 | 27 | 35 | 42 | 48 | 49 | 55 | 56 | 57 | 59 | 77 |
| **Theta_s40** | 05 | 09 | 10 | 13 | 14 | 17 | 19 | 21 | 22 | 23 | 27 | 35 | 42 | 44 | 48 | 49 | 56 | 58 | 59 | 77 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 21 | 27 | 35 | 41 | 50 | 53 | 54 | 56 | 62 | 63 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (5 numbers) 09, 21, 27, 35, 77
- **≥4/5 models**: (6 numbers) 02, 09, 21, 27, 35, 77
- **≥3/5 models**: (17 numbers) 02, 05, 09, 10, 13, 19, 21, 22, 23, 27, 35, 42, 48, 49, 56, 59, 77
- **≥2/5 models**: (30 numbers) 02, 05, 07, 08, 09, 10, 11, 12, 13, 17, 19, 21, 22, 23, 27, 35, 42, 44, 48, 49, 53, 54, 55, 56, 57, 59, 63, 71, 73, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 5/5 █████ |
| 09 | 5/5 █████ |
| 21 | 5/5 █████ |
| 77 | 5/5 █████ |
| 35 | 5/5 █████ |
| 02 | 4/5 ████ |
| 42 | 3/5 ███ |
| 22 | 3/5 ███ |
| 59 | 3/5 ███ |
| 19 | 3/5 ███ |
| 48 | 3/5 ███ |
| 05 | 3/5 ███ |
| 23 | 3/5 ███ |
| 13 | 3/5 ███ |
| 10 | 3/5 ███ |
| 49 | 3/5 ███ |
| 56 | 3/5 ███ |
| 57 | 2/5 ██ |
| 55 | 2/5 ██ |
| 17 | 2/5 ██ |
| 44 | 2/5 ██ |
| 12 | 2/5 ██ |
| 53 | 2/5 ██ |
| 73 | 2/5 ██ |
| 07 | 2/5 ██ |
| 71 | 2/5 ██ |
| 63 | 2/5 ██ |
| 11 | 2/5 ██ |
| 54 | 2/5 ██ |
| 08 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
