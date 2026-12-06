# KL8 Sparse Statistical Predictions — 2026-12-07

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2147 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 08 | 09 | 10 | 11 | 13 | 24 | 31 | 32 | 35 | 44 | 45 | 46 | 48 | 49 | 53 | 67 | 77 | 78 |
| **Theta_s20** | 03 | 05 | 08 | 09 | 10 | 11 | 13 | 24 | 25 | 31 | 35 | 44 | 45 | 46 | 48 | 49 | 53 | 56 | 77 | 78 |
| **Theta_s40** | 05 | 08 | 09 | 10 | 11 | 13 | 14 | 17 | 25 | 31 | 35 | 44 | 45 | 48 | 49 | 53 | 56 | 58 | 77 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 44 | 50 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (7 numbers) 08, 09, 11, 35, 44, 53, 77
- **≥4/5 models**: (7 numbers) 08, 09, 11, 35, 44, 53, 77
- **≥3/5 models**: (15 numbers) 02, 08, 09, 10, 11, 13, 31, 35, 44, 45, 48, 49, 53, 77, 78
- **≥2/5 models**: (31 numbers) 02, 03, 05, 07, 08, 09, 10, 11, 12, 13, 15, 21, 24, 25, 27, 31, 35, 44, 45, 46, 48, 49, 53, 54, 56, 63, 71, 73, 77, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 11 | 5/5 █████ |
| 08 | 5/5 █████ |
| 77 | 5/5 █████ |
| 44 | 5/5 █████ |
| 53 | 5/5 █████ |
| 35 | 5/5 █████ |
| 09 | 5/5 █████ |
| 13 | 3/5 ███ |
| 10 | 3/5 ███ |
| 49 | 3/5 ███ |
| 31 | 3/5 ███ |
| 45 | 3/5 ███ |
| 48 | 3/5 ███ |
| 78 | 3/5 ███ |
| 02 | 3/5 ███ |
| 24 | 2/5 ██ |
| 46 | 2/5 ██ |
| 03 | 2/5 ██ |
| 56 | 2/5 ██ |
| 25 | 2/5 ██ |
| 05 | 2/5 ██ |
| 27 | 2/5 ██ |
| 12 | 2/5 ██ |
| 73 | 2/5 ██ |
| 63 | 2/5 ██ |
| 07 | 2/5 ██ |
| 71 | 2/5 ██ |
| 54 | 2/5 ██ |
| 15 | 2/5 ██ |
| 21 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
