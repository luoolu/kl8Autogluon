# KL8 Sparse Statistical Predictions — 2026-12-03

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2143 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 08 | 09 | 14 | 17 | 18 | 21 | 25 | 26 | 30 | 40 | 44 | 46 | 48 | 51 | 55 | 56 | 77 | 78 | 79 |
| **Theta_s20** | 05 | 08 | 09 | 14 | 16 | 17 | 18 | 19 | 25 | 30 | 35 | 40 | 44 | 46 | 48 | 49 | 53 | 56 | 77 | 78 |
| **Theta_s40** | 05 | 08 | 09 | 14 | 16 | 17 | 25 | 30 | 35 | 44 | 45 | 48 | 49 | 50 | 53 | 56 | 58 | 69 | 77 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 41 | 44 | 50 | 53 | 54 | 63 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 27 | 35 | 39 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (3 numbers) 08, 09, 44
- **≥4/5 models**: (6 numbers) 08, 09, 35, 44, 53, 77
- **≥3/5 models**: (15 numbers) 05, 08, 09, 14, 16, 17, 25, 30, 35, 44, 48, 53, 56, 77, 78
- **≥2/5 models**: (33 numbers) 02, 05, 07, 08, 09, 11, 12, 14, 15, 16, 17, 18, 21, 25, 27, 30, 35, 40, 44, 46, 48, 49, 50, 51, 53, 54, 56, 63, 69, 71, 73, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 44 | 5/5 █████ |
| 09 | 5/5 █████ |
| 08 | 5/5 █████ |
| 77 | 4/5 ████ |
| 53 | 4/5 ████ |
| 35 | 4/5 ████ |
| 14 | 3/5 ███ |
| 25 | 3/5 ███ |
| 48 | 3/5 ███ |
| 78 | 3/5 ███ |
| 17 | 3/5 ███ |
| 56 | 3/5 ███ |
| 30 | 3/5 ███ |
| 05 | 3/5 ███ |
| 16 | 3/5 ███ |
| 46 | 2/5 ██ |
| 40 | 2/5 ██ |
| 18 | 2/5 ██ |
| 51 | 2/5 ██ |
| 21 | 2/5 ██ |
| 49 | 2/5 ██ |
| 50 | 2/5 ██ |
| 69 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 73 | 2/5 ██ |
| 63 | 2/5 ██ |
| 71 | 2/5 ██ |
| 07 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
