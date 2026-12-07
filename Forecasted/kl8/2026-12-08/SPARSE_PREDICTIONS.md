# KL8 Sparse Statistical Predictions — 2026-12-08

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2148 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 10 | 11 | 13 | 14 | 23 | 24 | 26 | 27 | 38 | 44 | 46 | 49 | 50 | 53 | 58 | 67 | 70 | 76 | 77 |
| **Theta_s20** | 08 | 09 | 10 | 11 | 13 | 14 | 23 | 26 | 31 | 35 | 44 | 45 | 46 | 49 | 50 | 53 | 58 | 70 | 77 | 78 |
| **Theta_s40** | 08 | 09 | 10 | 11 | 13 | 14 | 17 | 23 | 25 | 35 | 44 | 45 | 48 | 49 | 50 | 53 | 56 | 58 | 77 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 50 | 52 | 53 | 54 | 63 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (5 numbers) 08, 11, 44, 53, 77
- **≥4/5 models**: (8 numbers) 08, 09, 11, 35, 44, 50, 53, 77
- **≥3/5 models**: (15 numbers) 08, 09, 10, 11, 13, 14, 23, 27, 35, 44, 49, 50, 53, 58, 77
- **≥2/5 models**: (30 numbers) 02, 07, 08, 09, 10, 11, 12, 13, 14, 15, 21, 23, 26, 27, 35, 44, 45, 46, 49, 50, 52, 53, 54, 58, 63, 70, 71, 73, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 77 | 5/5 █████ |
| 11 | 5/5 █████ |
| 08 | 5/5 █████ |
| 44 | 5/5 █████ |
| 53 | 5/5 █████ |
| 50 | 4/5 ████ |
| 35 | 4/5 ████ |
| 09 | 4/5 ████ |
| 13 | 3/5 ███ |
| 10 | 3/5 ███ |
| 23 | 3/5 ███ |
| 58 | 3/5 ███ |
| 49 | 3/5 ███ |
| 27 | 3/5 ███ |
| 14 | 3/5 ███ |
| 70 | 2/5 ██ |
| 26 | 2/5 ██ |
| 46 | 2/5 ██ |
| 78 | 2/5 ██ |
| 45 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 73 | 2/5 ██ |
| 07 | 2/5 ██ |
| 63 | 2/5 ██ |
| 71 | 2/5 ██ |
| 54 | 2/5 ██ |
| 15 | 2/5 ██ |
| 21 | 2/5 ██ |
| 52 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
