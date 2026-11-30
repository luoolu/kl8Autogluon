# KL8 Sparse Statistical Predictions — 2026-12-01

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2141 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 06 | 07 | 09 | 13 | 14 | 15 | 17 | 30 | 32 | 35 | 40 | 44 | 45 | 46 | 49 | 53 | 56 | 69 | 77 | 78 |
| **Theta_s20** | 05 | 06 | 07 | 09 | 14 | 17 | 25 | 30 | 31 | 35 | 44 | 45 | 46 | 49 | 53 | 56 | 66 | 69 | 77 | 78 |
| **Theta_s40** | 05 | 07 | 09 | 14 | 16 | 17 | 25 | 31 | 35 | 44 | 45 | 49 | 53 | 56 | 58 | 63 | 69 | 75 | 77 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 39 | 41 | 52 | 53 | 54 | 63 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 39 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 80 |


## Cross-model consensus

- **≥5/5 models**: (4 numbers) 07, 09, 35, 53
- **≥4/5 models**: (6 numbers) 07, 09, 35, 44, 53, 69
- **≥3/5 models**: (15 numbers) 07, 09, 14, 15, 17, 35, 44, 45, 49, 53, 56, 63, 69, 77, 78
- **≥2/5 models**: (33 numbers) 02, 05, 06, 07, 08, 09, 11, 12, 14, 15, 16, 17, 21, 25, 27, 30, 31, 35, 39, 44, 45, 46, 49, 52, 53, 54, 56, 63, 69, 71, 73, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 53 | 5/5 █████ |
| 09 | 5/5 █████ |
| 07 | 5/5 █████ |
| 35 | 5/5 █████ |
| 44 | 4/5 ████ |
| 69 | 4/5 ████ |
| 14 | 3/5 ███ |
| 77 | 3/5 ███ |
| 56 | 3/5 ███ |
| 49 | 3/5 ███ |
| 78 | 3/5 ███ |
| 17 | 3/5 ███ |
| 45 | 3/5 ███ |
| 15 | 3/5 ███ |
| 63 | 3/5 ███ |
| 06 | 2/5 ██ |
| 46 | 2/5 ██ |
| 30 | 2/5 ██ |
| 25 | 2/5 ██ |
| 05 | 2/5 ██ |
| 31 | 2/5 ██ |
| 16 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 73 | 2/5 ██ |
| 71 | 2/5 ██ |
| 11 | 2/5 ██ |
| 54 | 2/5 ██ |
| 21 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
